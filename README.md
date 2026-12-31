# SeeKer — UBnormal Human and Object Feature Extraction

SeeKer extracts human pose features and object annotations from UBnormal videos and stores both in a unified frame-level record.

## Design

- **Dataset:** UBnormal only. HR-UBnormal is not used.
- **Human branch:** frozen pretrained AlphaPose checkpoint; outputs person boxes, 17 COCO keypoints and confidence values.
- **Object branch:** UBnormal instance masks plus `object_names_per_video.pkl`; outputs object instance IDs, category names and bounding boxes.
- **Output:** one JSONL file per video, one record per sampled frame, with both `humans` and `objects`.
- **Runtime:** Kaggle Notebook with GPU. Writes to `/kaggle/working`.

## Important distinction

The pretrained AlphaPose checkpoint is not the same as ImageNet-pretrained SE-ResNet-50 weights. Place an actual AlphaPose pose checkpoint in a Kaggle input dataset and configure its path. The loader intentionally fails if no checkpoint is supplied; it will not silently substitute random weights.

The UBnormal mask mapping is used only to interpret instance IDs. A missing mapping entry does **not** automatically prove that every nonzero mask instance is a human. The object extractor labels only IDs explicitly present in the mapping and preserves unknown IDs as `unmapped_instances` for audit.

## Kaggle setup

1. Add the UBnormal dataset to the notebook.
2. Add `object_names_per_video.pkl` as a Kaggle dataset.
3. Add the pretrained AlphaPose checkpoint as a Kaggle dataset.
4. Enable a GPU accelerator.
5. Open `notebooks/seeker_kaggle.ipynb` and execute cells from top to bottom.

Set the dataset paths and AlphaPose adapter configuration in `configs/kaggle.yaml`.

## AlphaPose adapter

AlphaPose implementations/checkpoints differ in backbone, detector, pose model and checkpoint key naming. Configure the installed AlphaPose repository/model factory and checkpoint in the YAML file. The generic adapter exposes a strict integration boundary; adapt its `predict()` method to the exact AlphaPose API/version used by the checkpoint. No incompatible model weights are loaded into SeeKer layers by assumption.

## Output schema

Each JSONL line represents one sampled frame:

```json
{
  "video_id": "abnormal_scene_11_scenario_3",
  "frame_index": 120,
  "timestamp_seconds": 4.0,
  "humans": [
    {
      "bbox_xyxy": [10, 20, 120, 250],
      "keypoints": [[0, 0, 0]],
      "pose_score": 0.91
    }
  ],
  "objects": [
    {
      "instance_id": 2,
      "category": "car",
      "bbox_xyxy": [140, 90, 400, 300]
    }
  ],
  "unmapped_instances": []
}
```

Coordinates are in original-frame pixel space. The keypoint list contains 17 COCO `[x, y, confidence]` triplets.

## Resume and integrity

The extractor skips a video only when its output file has a completion marker. Each processed frame is appended and flushed, making interrupted runs inspectable. A video is marked complete only after the full selected frame range has been processed.

## Scope

This repository implements feature extraction and serialization, not anomaly classification or training. The downstream human-object relational and temporal anomaly model will consume these JSONL files.
