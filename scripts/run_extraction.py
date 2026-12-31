from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeker.data.ubnormal import UBnormalIndex
from seeker.extraction.humans import AlphaPoseAdapter
from seeker.extraction.objects import UBnormalObjectExtractor
from seeker.extraction.pipeline import ExtractionPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/kaggle.yaml"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg = cfg["dataset"]
    pose_cfg = cfg["alphapose"]
    sampling_cfg = cfg["sampling"]
    output_cfg = cfg["output"]

    index = UBnormalIndex(
        root=dataset_cfg["ubnormal_root"],
        object_mapping_path=dataset_cfg["object_mapping_path"],
        annotation_suffix=dataset_cfg["annotation_suffix"],
        video_glob=dataset_cfg["video_glob"],
    )

    adapter = AlphaPoseAdapter(
        checkpoint_path=pose_cfg["checkpoint_path"],
        device=pose_cfg.get("device", "cuda"),
    )

    raise RuntimeError(
        "AlphaPose builder is deliberately not guessed. Install/configure the "
        "matching AlphaPose release and add its builder in "
        "src/seeker/extraction/alphapose_builder.py. The checkpoint path was "
        "validated, but model/config compatibility must be established first."
    )


if __name__ == "__main__":
    main()
