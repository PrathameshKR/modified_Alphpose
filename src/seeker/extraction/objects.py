from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class UBnormalObjectExtractor:
    """Convert UBnormal instance masks and per-video mappings into object records.

    IDs explicitly present in the mapping are treated as mapped non-person objects.
    IDs absent from the mapping are not guessed to be humans or objects; they are
    emitted as unmapped instances for auditing until the dataset convention is
    independently verified for the relevant split/video.
    """

    def __init__(self, mask_pattern: str = "{video_id}_{frame_id}_gt.png") -> None:
        self.mask_pattern = mask_pattern

    def mask_path(self, annotation_dir: Path, video_id: str, frame_index: int) -> Path:
        # Historical UBnormal files in the working notebook use four-digit frame IDs.
        frame_id = f"{int(frame_index):04d}"
        return annotation_dir / self.mask_pattern.format(
            video_id=video_id, frame_id=frame_id
        )

    def extract(
        self,
        annotation_dir: Path,
        video_id: str,
        frame_index: int,
        object_mapping: dict[int, str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        path = self.mask_path(annotation_dir, video_id, frame_index)
        if not path.is_file():
            raise FileNotFoundError(f"Instance mask missing: {path}")

        mask = np.asarray(Image.open(path))
        if mask.ndim == 3:
            # Preserve the first channel only for RGB-encoded replicated ID maps.
            if np.array_equal(mask[..., 0], mask[..., 1]) and np.array_equal(mask[..., 0], mask[..., 2]):
                mask = mask[..., 0]
            else:
                raise ValueError(
                    f"Expected a single-channel instance-ID mask, got {mask.shape}: {path}"
                )

        object_records: list[dict[str, Any]] = []
        unmapped: list[dict[str, Any]] = []

        for raw_id in np.unique(mask):
            instance_id = int(raw_id)
            if instance_id == 0:
                continue
            ys, xs = np.where(mask == raw_id)
            if len(xs) == 0:
                continue

            bbox = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1,
            ]

            category = object_mapping.get(instance_id)
            if category is None:
                unmapped.append({
                    "instance_id": instance_id,
                    "bbox_xyxy": bbox,
                    "pixel_area": int(len(xs)),
                })
            else:
                object_records.append({
                    "instance_id": instance_id,
                    "category": str(category),
                    "bbox_xyxy": bbox,
                    "pixel_area": int(len(xs)),
                })

        return object_records, unmapped
