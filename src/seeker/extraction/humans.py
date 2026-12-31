from __future__ import annotations

from typing import Any

import numpy as np


class AlphaPoseAdapter:
    """Strict adapter boundary for a frozen pretrained AlphaPose model.

    AlphaPose releases differ in model construction, config and checkpoint format.
    Implement/load the exact release here; do not load a checkpoint into an
    unrelated SeeKer model by matching tensor shapes alone.
    """

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        from pathlib import Path
        import torch

        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(
            device if device == "cpu" or torch.cuda.is_available() else "cpu"
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                "A real pretrained AlphaPose checkpoint is required. "
                f"Configured checkpoint does not exist: {self.checkpoint_path}"
            )
        self.model = None

    def load(self, builder: Any) -> None:
        """Load a model built by the matching AlphaPose release.

        builder(checkpoint_path, device) must return a ready-to-run model.
        """
        self.model = builder(self.checkpoint_path, self.device)
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def normalize_predictions(predictions: Any) -> list[dict[str, Any]]:
        """Normalize adapter output to bbox_xyxy, keypoints[17,3], pose_score.

        The AlphaPose-specific builder/predictor must return a list of dicts
        with these keys. Keypoints must be original-image pixel coordinates.
        """
        normalized = []
        for item in predictions:
            bbox = np.asarray(item["bbox_xyxy"], dtype=np.float32).reshape(4)
            keypoints = np.asarray(item["keypoints"], dtype=np.float32).reshape(17, 3)
            score = float(item.get("pose_score", np.nan))
            normalized.append({
                "bbox_xyxy": bbox.tolist(),
                "keypoints": keypoints.tolist(),
                "pose_score": score,
            })
        return normalized

    def predict(self, rgb_frame: np.ndarray) -> list[dict[str, Any]]:
        if self.model is None:
            raise RuntimeError(
                "AlphaPose model is not loaded. Call load() with a builder "
                "for the exact installed AlphaPose version."
            )
        # Model-specific preprocessing and inference belong in the configured
        # AlphaPose builder/adapter; require a normalized predictor interface.
        if not hasattr(self.model, "predict_frame"):
            raise TypeError(
                "Loaded AlphaPose model must expose predict_frame(rgb_frame) "
                "returning normalized person predictions."
            )
        return self.normalize_predictions(self.model.predict_frame(rgb_frame))
