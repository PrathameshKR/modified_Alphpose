from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class UBnormalVideo:
    video_id: str
    video_path: Path
    annotation_dir: Path


class UBnormalIndex:
    """Discover UBnormal MP4 files, annotation folders, and per-video object IDs."""

    def __init__(
        self,
        root: str | Path,
        object_mapping_path: str | Path,
        annotation_suffix: str = "_annotations",
        video_glob: str = "**/*.mp4",
    ) -> None:
        self.root = Path(root)
        self.mapping_path = Path(object_mapping_path)
        self.annotation_suffix = annotation_suffix

        if not self.root.is_dir():
            raise FileNotFoundError(f"UBnormal root not found: {self.root}")
        if not self.mapping_path.is_file():
            raise FileNotFoundError(
                f"object_names_per_video.pkl not found: {self.mapping_path}"
            )

        with self.mapping_path.open("rb") as f:
            raw_mapping = pickle.load(f)

        if not isinstance(raw_mapping, dict):
            raise TypeError("Expected object_names_per_video.pkl to contain a dict.")

        self.object_mapping: dict[str, dict[int, str]] = {}
        for video_id, per_video in raw_mapping.items():
            if not isinstance(per_video, dict):
                continue
            self.object_mapping[str(video_id)] = {
                int(instance_id): self._category_name(category)
                for instance_id, category in per_video.items()
            }

        self.videos: list[UBnormalVideo] = []
        for video_path in sorted(self.root.glob(video_glob)):
            video_id = video_path.stem
            annotation_dir = (
                video_path.parent / f"{video_id}{annotation_suffix}"
            )
            if annotation_dir.is_dir():
                self.videos.append(
                    UBnormalVideo(video_id, video_path, annotation_dir)
                )

        if not self.videos:
            raise RuntimeError(
                f"No MP4 videos with sibling '*{annotation_suffix}' folders "
                f"were found below {self.root}."
            )

    @staticmethod
    def _category_name(value: Any) -> str:
        if isinstance(value, dict):
            for key in ("category", "class", "class_name", "name", "label"):
                if key in value:
                    return str(value[key])
        return str(value)

    def mapping_for(self, video_id: str) -> dict[int, str]:
        return self.object_mapping.get(video_id, {})

    def has_mapping(self, video_id: str) -> bool:
        return video_id in self.object_mapping

    def list_videos(self) -> list[UBnormalVideo]:
        return self.videos


class VideoFrameReader:
    """Sequentially read frames while retaining source video metadata."""

    def __init__(self, video_path: str | Path) -> None:
        self.path = str(video_path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def read(self, frame_index: int) -> np.ndarray | None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, bgr = self.cap.read()
        if not ok:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "VideoFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def frame_stride_for_target_fps(source_fps: float, target_fps: float | None) -> int:
    if target_fps is None:
        return 1
    if target_fps <= 0:
        raise ValueError("target_fps must be positive or null.")
    if source_fps <= 0:
        return 1
    return max(1, int(round(source_fps / target_fps)))


def iter_frame_indices(
    frame_count: int,
    stride: int = 1,
    max_frames: int | None = None,
) -> Iterator[int]:
    if stride < 1:
        raise ValueError("frame stride must be >= 1")
    emitted = 0
    for frame_index in range(0, frame_count, stride):
        if max_frames is not None and emitted >= max_frames:
            break
        yield frame_index
        emitted += 1
