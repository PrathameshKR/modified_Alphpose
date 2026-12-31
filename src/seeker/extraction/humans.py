from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


class AlphaPoseAdapter:
    """Frozen official AlphaPose COCO-17 pose estimator.

    UBnormal instance masks provide the human boxes, so this adapter runs only
    the AlphaPose pose model and does not load/use AlphaPose's external detector.
    """

    def __init__(
        self,
        repository_path: str | Path,
        config_path: str | Path,
        checkpoint_path: str | Path,
        device: str = "cuda",
        batch_size: int = 16,
    ) -> None:
        self.repository_path = Path(repository_path)
        self.config_path = Path(config_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.requested_device = device
        self.device = torch.device(
            device if device == "cpu" or torch.cuda.is_available() else "cpu"
        )
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("AlphaPose batch_size must be >= 1.")

        self.model = None
        self.cfg = None
        self._crop_functions = None
        self.input_h = 256
        self.input_w = 192
        self.heatmap_h = 64
        self.heatmap_w = 48

    @staticmethod
    def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
        if not isinstance(checkpoint, dict):
            raise TypeError("AlphaPose checkpoint must contain a state dictionary.")

        state = checkpoint
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

        if state and all(k.startswith("module.") for k in state):
            state = {k[len("module."):]: v for k, v in state.items()}

        if not state or not all(torch.is_tensor(v) for v in state.values()):
            raise TypeError(
                "Could not identify a plain AlphaPose model state_dict in checkpoint."
            )
        return state

    def load(self) -> None:
        if not self.repository_path.is_dir():
            raise FileNotFoundError(
                f"Official AlphaPose source not found: {self.repository_path}. "
                "Clone MVIG-SJTU/AlphaPose in the Kaggle setup cell."
            )
        if not self.config_path.is_file():
            raise FileNotFoundError(f"AlphaPose config not found: {self.config_path}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"AlphaPose checkpoint not found: {self.checkpoint_path}. "
                "Attach fast_res50_256x192.pth as a Kaggle Dataset."
            )

        repo_str = str(self.repository_path.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        try:
            from alphapose.models import builder
            from alphapose.utils.config import update_config
            from alphapose.utils.bbox import (
                _box_to_center_scale,
                _center_scale_to_box,
            )
            from alphapose.utils.transforms import (
                get_affine_transform,
                im_to_torch,
                heatmap_to_coord_simple,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not import the official AlphaPose source. Check that the "
                "repository is cloned and its Python dependencies are installed."
            ) from exc

        self.cfg = update_config(str(self.config_path))
        num_joints = int(self.cfg.DATA_PRESET.NUM_JOINTS)
        if num_joints != 17:
            raise ValueError(
                f"Expected the COCO-17 AlphaPose checkpoint/config, got {num_joints} joints."
            )

        image_size = list(self.cfg.DATA_PRESET.IMAGE_SIZE)
        heatmap_size = list(self.cfg.DATA_PRESET.HEATMAP_SIZE)
        if len(image_size) != 2 or len(heatmap_size) != 2:
            raise ValueError("Unexpected AlphaPose input/heatmap size in config.")

        self.input_h, self.input_w = int(image_size[0]), int(image_size[1])
        self.heatmap_h, self.heatmap_w = int(heatmap_size[0]), int(heatmap_size[1])

        self.model = builder.build_sppe(
            self.cfg.MODEL,
            preset_cfg=self.cfg.DATA_PRESET,
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = self._extract_state_dict(checkpoint)

        # Strict loading is intentional: no partial/random pose head is allowed.
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        aspect_ratio = self.input_w / self.input_h
        self._crop_functions = {
            "box_to_center_scale": _box_to_center_scale,
            "center_scale_to_box": _center_scale_to_box,
            "get_affine_transform": get_affine_transform,
            "im_to_torch": im_to_torch,
            "heatmap_to_coord": heatmap_to_coord_simple,
            "aspect_ratio": aspect_ratio,
        }

        print("AlphaPose model:", self.cfg.MODEL.TYPE)
        print("AlphaPose joints:", num_joints)
        print("Pose input:", (self.input_h, self.input_w))
        print("Heatmap:", (self.heatmap_h, self.heatmap_w))
        print("Checkpoint loaded strictly:", self.checkpoint_path.name)
        print("Device:", self.device)
        print("All AlphaPose parameters frozen:", not any(
            p.requires_grad for p in self.model.parameters()
        ))

    def _prepare_person_crop(
        self,
        rgb_frame: np.ndarray,
        bbox_xyxy: list[float] | tuple[float, ...],
    ) -> tuple[torch.Tensor, list[float]]:
        funcs = self._crop_functions
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        width, height = x2 - x1, y2 - y1
        if width < 2 or height < 2:
            raise ValueError(f"Degenerate human bounding box: {bbox_xyxy}")

        center, scale = funcs["box_to_center_scale"](
            x1, y1, width, height, funcs["aspect_ratio"]
        )

        trans = funcs["get_affine_transform"](
            center,
            scale,
            0,
            [self.input_w, self.input_h],
        )

        crop = cv2.warpAffine(
            rgb_frame,
            trans,
            (self.input_w, self.input_h),
            flags=cv2.INTER_LINEAR,
        )

        tensor = funcs["im_to_torch"](crop)
        # Match AlphaPose SimpleTransform.test_transform normalization.
        tensor[0].add_(-0.406)
        tensor[1].add_(-0.457)
        tensor[2].add_(-0.480)

        decode_bbox = funcs["center_scale_to_box"](center, scale)
        return tensor, [float(v) for v in decode_bbox]

    def predict(
        self,
        rgb_frame: np.ndarray,
        person_instances: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.model is None or self._crop_functions is None:
            raise RuntimeError("Call AlphaPoseAdapter.load() before predict().")
        if not person_instances:
            return []

        crops: list[torch.Tensor] = []
        decode_boxes: list[list[float]] = []
        for person in person_instances:
            crop, decode_box = self._prepare_person_crop(
                rgb_frame, person["bbox_xyxy"]
            )
            crops.append(crop)
            decode_boxes.append(decode_box)

        results: list[dict[str, Any]] = []
        heatmap_to_coord = self._crop_functions["heatmap_to_coord"]

        with torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                end = min(start + self.batch_size, len(crops))
                batch = torch.stack(crops[start:end]).to(self.device)
                heatmaps = self.model(batch)

                if isinstance(heatmaps, (tuple, list)):
                    heatmaps = heatmaps[0]
                if heatmaps.ndim != 4 or heatmaps.shape[1] != 17:
                    raise RuntimeError(
                        f"AlphaPose returned unexpected heatmap shape: {tuple(heatmaps.shape)}"
                    )

                heatmaps = heatmaps.detach().cpu()
                for local_idx, heatmap in enumerate(heatmaps):
                    person_idx = start + local_idx
                    coords, scores = heatmap_to_coord(
                        heatmap,
                        decode_boxes[person_idx],
                    )
                    coords = np.asarray(coords, dtype=np.float32).reshape(17, 2)
                    scores = np.asarray(scores, dtype=np.float32).reshape(17, 1)
                    keypoints = np.concatenate([coords, scores], axis=1)

                    person = person_instances[person_idx]
                    results.append({
                        "instance_id": int(person["instance_id"]),
                        "bbox_xyxy": [
                            float(v) for v in person["bbox_xyxy"]
                        ],
                        "keypoints": keypoints.tolist(),
                        "pose_score": float(np.mean(scores)),
                    })

        return results
