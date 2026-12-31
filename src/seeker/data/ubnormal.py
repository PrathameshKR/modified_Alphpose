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
    """Discover UBnormal videos and their sibling instance-mask folders."""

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
                f"Object mapping not found: {self.mapping_path}"
            )

        with self.mapping_path.open("rb") as f:
            self.object_mapping: dict[str, dict[Any, str]] = pickle.load(f)

        self.videos: list[UBnormalVideo] = []
        for video_path in sorted(self.root.glob(video_glob)):
            video_id = video_path.stem
            annotation_dir = video_path.parent / f"{video_id}{annotation_suffix}"
            if annotation_dir.is_dir():
                self.videos.append(
                    UBnormalVideo(video_id, video_path, annotation_dir)
                )

        if not self.videos:
            raise RuntimeError(
                f"No UBnormal videos with annotation folders found below {self.root}"
            )

    def mapping_for(self, video_id: str) -> dict[int, str]:
        raw = self.object_mapping.get(video_id, {})
        return {int(instance_id): str(name) for instance_id, name in raw.items()}

    def list_videos(self) -> list[UBnormalVideo]:
        return self.videos


class VideoFrameReader:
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


def iter_frame_indices(frame_count: int, stride: int = 1, max_frames: int | None = None) -> Iterator[int]:
    if stride < 1:
        raise ValueError("frame stride must be >= 1")
    indices = range(0, frame_count, stride)
    if max_frames is not None:
        indices = list(indices)[:max_frames]
    yield from indices
