from __future__ import annotations

from pathlib import Path
from typing import Any

from tqdm import tqdm

from seeker.data.ubnormal import (
    UBnormalIndex,
    VideoFrameReader,
    iter_frame_indices,
)
from seeker.extraction.humans import AlphaPoseAdapter
from seeker.extraction.objects import UBnormalObjectExtractor
from seeker.utils.io import append_jsonl, write_json


class ExtractionPipeline:
    def __init__(
        self,
        index: UBnormalIndex,
        human_extractor: AlphaPoseAdapter,
        object_extractor: UBnormalObjectExtractor,
        output_dir: str | Path,
        frame_stride: int = 1,
        max_frames_per_video: int | None = None,
        skip_completed: bool = True,
    ) -> None:
        self.index = index
        self.human_extractor = human_extractor
        self.object_extractor = object_extractor
        self.output_dir = Path(output_dir)
        self.frame_stride = frame_stride
        self.max_frames_per_video = max_frames_per_video
        self.skip_completed = skip_completed

    def run_video(self, video) -> dict[str, Any]:
        output_path = self.output_dir / f"{video.video_id}.jsonl"
        done_path = self.output_dir / f"{video.video_id}.done.json"

        if self.skip_completed and done_path.is_file() and output_path.is_file():
            return {"video_id": video.video_id, "status": "skipped_complete"}

        mapping = self.index.mapping_for(video.video_id)
        frame_records = 0
        missing_masks = 0

        with VideoFrameReader(video.video_path) as reader:
            selected = list(iter_frame_indices(
                reader.frame_count,
                self.frame_stride,
                self.max_frames_per_video
            ))
            for frame_index in tqdm(
                selected, desc=video.video_id, leave=False
            ):
                frame = reader.read(frame_index)
                if frame is None:
                    continue

                humans = self.human_extractor.predict(frame)
                try:
                    objects, unmapped = self.object_extractor.extract(
                        video.annotation_dir,
                        video.video_id,
                        frame_index,
                        mapping,
                    )
                except FileNotFoundError:
                    missing_masks += 1
                    continue

                record = {
                    "video_id": video.video_id,
                    "frame_index": int(frame_index),
                    "timestamp_seconds": (
                        frame_index / reader.fps if reader.fps > 0 else None
                    ),
                    "frame_width": int(frame.shape[1]),
                    "frame_height": int(frame.shape[0]),
                    "humans": humans,
                    "objects": objects,
                    "unmapped_instances": unmapped,
                }
                append_jsonl(output_path, record)
                frame_records += 1

        summary = {
            "video_id": video.video_id,
            "status": "completed",
            "frames_written": frame_records,
            "missing_mask_frames": missing_masks,
            "output_file": str(output_path),
            "object_mapping_present": video.video_id in self.index.object_mapping,
        }
        write_json(done_path, summary)
        return summary

    def run(self) -> list[dict[str, Any]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        for video in self.index.list_videos():
            summaries.append(self.run_video(video))
        return summaries
