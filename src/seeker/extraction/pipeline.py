from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from seeker.data.ubnormal import (
    UBnormalIndex,
    VideoFrameReader,
    frame_stride_for_target_fps,
    iter_frame_indices,
)
from seeker.extraction.humans import AlphaPoseAdapter
from seeker.extraction.objects import UBnormalInstanceParser
from seeker.utils.io import append_jsonl, write_json


class ExtractionPipeline:
    def __init__(
        self,
        index: UBnormalIndex,
        human_extractor: AlphaPoseAdapter,
        instance_parser: UBnormalInstanceParser,
        output_dir: str | Path,
        target_fps: float | None = 1.0,
        max_frames_per_video: int | None = None,
        skip_completed: bool = True,
    ) -> None:
        self.index = index
        self.human_extractor = human_extractor
        self.instance_parser = instance_parser
        self.output_dir = Path(output_dir)
        self.target_fps = target_fps
        self.max_frames_per_video = max_frames_per_video
        self.skip_completed = skip_completed

    @staticmethod
    def _already_written_frames(output_path: Path) -> set[int]:
        written: set[int] = set()
        if not output_path.is_file():
            return written
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    written.add(int(record["frame_index"]))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    # Ignore a corrupt/incomplete line; the frame can be retried.
                    continue
        return written

    def run_video(self, video) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"{video.video_id}.jsonl"
        done_path = self.output_dir / f"{video.video_id}.done.json"
        progress_path = self.output_dir / f"{video.video_id}.progress.json"

        if self.skip_completed and done_path.is_file() and output_path.is_file():
            return {"video_id": video.video_id, "status": "skipped_complete"}

        already_written = self._already_written_frames(output_path)
        frames_written_this_run = 0
        missing_masks = 0
        failed_frames = 0

        with VideoFrameReader(video.video_path) as reader:
            stride = frame_stride_for_target_fps(
                reader.fps, self.target_fps
            )
            total_selected_frames = (
                (reader.frame_count + stride - 1) // stride
                if reader.frame_count > 0 else 0
            )
            selected_limit = total_selected_frames
            if self.max_frames_per_video is not None:
                selected_limit = min(
                    total_selected_frames,
                    max(0, int(self.max_frames_per_video)),
                )

            selected = iter_frame_indices(
                reader.frame_count,
                stride=stride,
                max_frames=self.max_frames_per_video,
            )

            for frame_index in tqdm(
                selected, desc=video.video_id, leave=False
            ):
                if frame_index in already_written:
                    continue

                rgb_frame = reader.read(frame_index)
                if rgb_frame is None:
                    failed_frames += 1
                    continue

                try:
                    human_instances, object_records = self.instance_parser.parse(
                        annotation_dir=video.annotation_dir,
                        video_id=video.video_id,
                        frame_index=frame_index,
                        object_mapping=self.index.mapping_for(video.video_id),
                        expected_frame_shape=rgb_frame.shape[:2],
                    )
                except FileNotFoundError:
                    missing_masks += 1
                    continue

                # UBnormal mask-derived boxes act as person proposals.
                # AlphaPose performs only keypoint estimation on these ROIs.
                human_poses = self.human_extractor.predict(
                    rgb_frame, human_instances
                )

                record = {
                    "video_id": video.video_id,
                    "frame_index": int(frame_index),
                    "timestamp_seconds": (
                        frame_index / reader.fps if reader.fps > 0 else None
                    ),
                    "frame_width": int(rgb_frame.shape[1]),
                    "frame_height": int(rgb_frame.shape[0]),
                    "human_detection_source": "ubnormal_instance_mask",
                    "pose_model": "AlphaPose FastPose ResNet50 COCO-17 (frozen)",
                    "object_mapping_present": self.index.has_mapping(video.video_id),
                    "humans": human_poses,
                    "objects": object_records,
                }

                append_jsonl(output_path, record)
                already_written.add(frame_index)
                frames_written_this_run += 1

        complete_run = selected_limit >= total_selected_frames
        summary = {
            "video_id": video.video_id,
            "status": "completed" if complete_run else "partial",
            "frames_selected_for_run": selected_limit,
            "frames_written_total": len(already_written),
            "frames_written_this_run": frames_written_this_run,
            "missing_mask_frames": missing_masks,
            "failed_video_reads": failed_frames,
            "object_mapping_present": self.index.has_mapping(video.video_id),
            "output_file": str(output_path),
        }

        # A smoke test or limited run must never create a completion marker.
        if complete_run:
            write_json(done_path, summary)
            if progress_path.exists():
                progress_path.unlink()
        else:
            write_json(progress_path, summary)

        return summary

    def run(self, max_videos: int | None = None) -> list[dict[str, Any]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        videos = self.index.list_videos()
        if max_videos is not None:
            videos = videos[:max_videos]

        summaries = []
        for video in videos:
            summaries.append(self.run_video(video))
        return summaries
