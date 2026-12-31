# SeeKer — UBnormal Human and Object Extraction

SeeKer extracts human pose and object information from **UBnormal only**. It writes both types of information into the same frame-level record.

## Agreed extraction design

1. Read an RGB frame from a UBnormal video.
2. Read its aligned UBnormal instance-ID mask: `{video_id}_{frame_index:04d}_gt.png`.
3. Use `object_names_per_video.pkl` to interpret instance IDs:
   - IDs listed in the current video's mapping are non-human object instances; their mapped values are the object categories.
   - Nonzero IDs absent from that video's mapping are treated as human instances, consistent with the instance-association logic in the original project notebook.
4. Compute a bounding box from each human instance mask and pass that box to a **frozen pretrained AlphaPose COCO-17 pose model**.
5. Compute object boxes directly from the corresponding object masks.
6. Write human poses and objects together to one JSONL file per video.

HR-UBnormal is not used. No pose-label training is performed in this extraction stage.

## AlphaPose implementation

This project uses the official [MVIG-SJTU/AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) FastPose ResNet-50 COCO-17 configuration and pretrained checkpoint. The UBnormal mask supplies person regions, so AlphaPose's external person detector is bypassed; the pretrained pose model estimates keypoints inside those person crops.

Official model zoo:
- Config: `configs/coco/resnet/256x192_res50_lr1e-3_1x.yaml`
- Checkpoint: `fast_res50_256x192.pth`
- Official model zoo download: [AlphaPose MODEL_ZOO.md](https://github.com/MVIG-SJTU/AlphaPose/blob/master/docs/MODEL_ZOO.md)

The checkpoint is not committed to this repository. Attach it to the Kaggle notebook as a Kaggle Dataset and set its path in the notebook/config. The loader uses strict state-dictionary loading and fails on incompatible checkpoint/model combinations; it never silently falls back to random pose weights.

## Repository layout

```text
configs/kaggle.yaml
notebooks/seeker_kaggle.ipynb
scripts/
  inspect_ubnormal.py
  run_extraction.py
src/seeker/
  data/ubnormal.py
  extraction/
    humans.py
    objects.py
    pipeline.py
  utils/io.py
```

## Kaggle setup

1. Create/attach Kaggle Datasets for UBnormal, `object_names_per_video.pkl`, and the AlphaPose checkpoint.
2. Enable a GPU accelerator and Internet for cloning the official AlphaPose source and downloading any missing Python dependencies/ImageNet initialization weights.
3. Open `notebooks/seeker_kaggle.ipynb`.
4. Run the setup and dataset-inspection cells.
5. Run the one-video/one-frame smoke test before starting the full extraction.
6. The full pipeline writes to `/kaggle/working/seeker_outputs`.

The notebook discovers the mapping file and AlphaPose checkpoint under `/kaggle/input`, then writes an explicit runtime YAML config. Check the printed paths before starting.

## Output format

One `{video_id}.jsonl` file is created per video. Every line represents one sampled frame and contains both humans and objects:

```json
{
  "video_id": "abnormal_scene_1_scenario_1",
  "frame_index": 45,
  "timestamp_seconds": 1.5,
  "frame_width": 1080,
  "frame_height": 720,
  "humans": [
    {
      "instance_id": 1,
      "bbox_xyxy": [110, 70, 350, 650],
      "keypoints": [
        [180.2, 105.6, 0.91]
      ],
      "pose_score": 0.82
    }
  ],
  "objects": [
    {
      "instance_id": 2,
      "category": "car",
      "bbox_xyxy": [400, 260, 810, 620],
      "pixel_area": 48210
    }
  ]
}
```

The example keypoint list is abbreviated. Real output contains 17 COCO `[x, y, confidence]` triplets. Coordinates and boxes are in original-frame pixel space.

## Sampling, resuming, and outputs

- `sampling.target_fps: 1.0` is the default to keep Kaggle extraction manageable. Set it to `null` to process every source frame.
- `sampling.max_frames_per_video` can limit a smoke test.
- Each JSONL line is flushed to disk. If a Kaggle session stops, rerunning the pipeline skips frame indices already written.
- A `.done.json` marker is written only when the selected frame range completes.
- Large datasets, checkpoints, and extracted outputs are excluded from Git.

## Important assumptions to audit

The per-video mapping convention follows the original notebook: mapped nonzero IDs are objects; unmapped nonzero IDs are humans. If a mapping file is missing for a video, all nonzero mask IDs will consequently be treated as humans. The pipeline records whether a video had a mapping entry so this can be audited. Verify that this convention matches the annotation version attached to Kaggle.

This repository is an extraction pipeline. It does not train an anomaly detector or the AlphaPose model.
## Frozen AlphaPose compatibility note

The current extraction runtime invokes the official AlphaPose FastPose ResNet-50 COCO-17 network as a frozen human-pose estimator on UBnormal mask-derived person crops. This is intentionally **not** the same as loading the official checkpoint into the earlier custom SeeKer multi-scale C2–C5 ROI-fusion model. The architectures and head parameter layouts differ; loading by tensor shape or silently skipping unmatched weights would not be a valid pretrained initialization. The existing custom multi-scale network should only be made the runtime model after a separately verified weight-transfer design and validation.

For the current extraction objective—derive human keypoints and object boxes from UBnormal without pose training—the complete frozen AlphaPose estimator is the defensible baseline. Its detector is bypassed because UBnormal's masks already provide person proposals.

## Upstream AlphaPose license

AlphaPose's upstream README states that the project is available for free non-commercial use and requires a separate agreement for commercial use. Review the [upstream license and usage terms](https://github.com/MVIG-SJTU/AlphaPose) and the checkpoint/model terms before distributing this project or using it commercially.
