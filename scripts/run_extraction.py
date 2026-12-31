from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeker.data.ubnormal import UBnormalIndex
from seeker.extraction.humans import AlphaPoseAdapter
from seeker.extraction.objects import UBnormalInstanceParser
from seeker.extraction.pipeline import ExtractionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract frozen AlphaPose human poses and UBnormal object boxes."
    )
    parser.add_argument("--config", default=str(ROOT / "configs/kaggle.yaml"))
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames-per-video", type=int, default=None)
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
        annotation_suffix=dataset_cfg.get("annotation_suffix", "_annotations"),
        video_glob=dataset_cfg.get("video_glob", "**/*.mp4"),
    )

    adapter = AlphaPoseAdapter(
        repository_path=pose_cfg["repository_path"],
        config_path=pose_cfg["config_path"],
        checkpoint_path=pose_cfg["checkpoint_path"],
        device=pose_cfg.get("device", "cuda"),
        batch_size=pose_cfg.get("batch_size", 16),
    )
    adapter.load()

    max_frames = (
        args.max_frames_per_video
        if args.max_frames_per_video is not None
        else sampling_cfg.get("max_frames_per_video")
    )

    pipeline = ExtractionPipeline(
        index=index,
        human_extractor=adapter,
        instance_parser=UBnormalInstanceParser(),
        output_dir=output_cfg["directory"],
        target_fps=sampling_cfg.get("target_fps", 1.0),
        max_frames_per_video=max_frames,
        skip_completed=output_cfg.get("skip_completed_videos", True),
    )

    summaries = pipeline.run(max_videos=args.max_videos)

    print("\nEXTRACTION SUMMARY")
    for summary in summaries:
        print(summary)

    print("\nOutput directory:", output_cfg["directory"])


if __name__ == "__main__":
    main()
