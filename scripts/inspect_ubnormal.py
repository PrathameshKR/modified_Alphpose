from __future__ import annotations

import argparse

from seeker.data.ubnormal import UBnormalIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--mapping", required=True)
    args = parser.parse_args()

    index = UBnormalIndex(args.root, args.mapping)
    mapped = sum(v.video_id in index.object_mapping for v in index.videos)
    print("Videos discovered:", len(index.videos))
    print("Videos with mapping entry:", mapped)
    print("Videos without mapping entry:", len(index.videos) - mapped)
    for video in index.videos[:10]:
        print(video.video_id, "mapping:", video.video_id in index.object_mapping)


if __name__ == "__main__":
    main()
