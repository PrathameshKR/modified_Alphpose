from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class UBnormalInstanceParser:
    """Convert one UBnormal instance-ID mask into human and object annotations.

    Annotation convention used by the original SeeKer notebook:
      * an instance ID present in object_names_per_video[video_id] is a
        non-human object, and its mapped value is its category;
      * any other nonzero instance ID is a human instance.

    This is a video-specific lookup. A video with no mapping entry therefore
    yields human instances only, matching the original association logic.
    """

    def mask_path(
        self,
        annotation_dir: str | Path,
        video_id: str,
        frame_index: int,
    ) -> Path:
        frame_id = f"{int(frame_index):04d}"
        return Path(annotation_dir) / f"{video_id}_{frame_id}_gt.png"

    @staticmethod
    def _bbox_from_pixels(xs: np.ndarray, ys: np.ndarray) -> list[int]:
        # Half-open xyxy coordinates: x2/y2 are one past the last mask pixel.
        return [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        ]

    def parse(
        self,
        annotation_dir: str | Path,
        video_id: str,
        frame_index: int,
        object_mapping: dict[int, str],
        expected_frame_shape: tuple[int, int] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        path = self.mask_path(annotation_dir, video_id, frame_index)
        if not path.is_file():
            raise FileNotFoundError(f"UBnormal instance mask missing: {path}")

        mask = np.asarray(Image.open(path))
        if mask.ndim == 3:
            if (
                np.array_equal(mask[..., 0], mask[..., 1])
                and np.array_equal(mask[..., 0], mask[..., 2])
            ):
                mask = mask[..., 0]
            else:
                raise ValueError(
                    f"Expected a single-channel instance-ID map, got {mask.shape}: {path}"
                )

        if expected_frame_shape is not None and tuple(mask.shape[:2]) != tuple(expected_frame_shape):
            raise ValueError(
                f"Mask/frame size mismatch for {video_id} frame {frame_index}: "
                f"mask={mask.shape[:2]}, frame={expected_frame_shape}"
            )

        humans: list[dict[str, Any]] = []
        objects: list[dict[str, Any]] = []

        for raw_id in np.unique(mask):
            instance_id = int(raw_id)
            if instance_id == 0:
                continue

            ys, xs = np.where(mask == raw_id)
            if xs.size == 0:
                continue

            record = {
                "instance_id": instance_id,
                "bbox_xyxy": self._bbox_from_pixels(xs, ys),
                "pixel_area": int(xs.size),
            }

            if instance_id in object_mapping:
                objects.append({
                    **record,
                    "category": str(object_mapping[instance_id]),
                })
            else:
                humans.append(record)

        return humans, objects
