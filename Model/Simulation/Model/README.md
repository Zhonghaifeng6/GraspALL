# GraspALL Model

Clean PyTorch implementation of **GraspALL: Adaptive Structural Compensation from Illumination Variation for Robotic Garment Grasping in Any Low-Light Conditions**.

The code is organized as a three-stage model, matching the paper:

- **Stage A / Stage-1**: Parametric Luminance Curve (PLC) and Luminance Response Library (LRL).
- **Stage B / Stage-2**: Illumination-guided Structural Response Library (SRL) from RGB-D and Canny supervision.
- **Stage C / Stage-3**: Retinex-style feature decomposition, response-library attention, semantic mask prediction, and depth-optimal grasp-point search.

## Repository Layout

```text
Model/
├── graspall/
│   ├── config.py      # Defaults and dataset split settings
│   ├── data.py        # Bed/Sofa grouped 12-illumination datasets
│   ├── grasp.py       # Depth-optimal grasp point search
│   ├── layers.py      # UNet-style reusable blocks
│   ├── metrics.py     # Dice and mIoU helpers
│   ├── training.py    # Logging, metrics, checkpoints, visualization helpers
│   └── model.py       # PLC, LRL, SRL, and GraspALL model
├── train.py           # Unified three-stage training entry
├── infer.py           # Single-sample inference entry
└── requirements.txt
```

## Data Format

Each scene folder should follow the same structure:

```text
Data/Bed/
├── RGB/rgb_{illumination_id}_{group_id}.png
├── Depth/depth_{illumination_id}_{group_id}.png
├── Label/label_{illumination_id}_{group_id}.png
└── Json/json_{illumination_id}_{group_id}.json
```

`Data/Sofa` is expected to use the same layout when available.

The default split is group-based:

- train: `542` groups per scene, `542 * 12 = 6504` images
- test: `99` groups per scene, `99 * 12 = 1188` images

All 12 illumination variants of the same group stay in the same split.

## Training

Run the stages in order:

```bash
cd /home/hanwenshuo/code/GraspALL/Model

python train.py --stage stage1 --epochs 100 --batch-size 1
python train.py --stage stage2 --epochs 100 --batch-size 1
python train.py --stage stage3 --epochs 100 --batch-size 1
```

Or run the full pipeline:

```bash
python train.py --stage all --epochs 100 --batch-size 1
```

Training outputs are written under `Model/checkpoints` by default:

```text
checkpoints/
├── config.json
├── metrics.csv
├── train.log
├── stage1/
│   ├── plc.pt
│   ├── luminance_library.pt
│   ├── stage1_model.pt
│   ├── latest/
│   ├── best/
│   └── epochs/epoch_XXX/
├── stage2/
│   ├── structural_library.pt
│   ├── stage2_model.pt
│   ├── latest/
│   ├── best/
│   └── epochs/epoch_XXX/
├── stage3/
│   ├── latest/
│   ├── best/
│   └── epochs/epoch_XXX/
└── visualizations/
    ├── stage1/epoch_XXX.png
    ├── stage2/epoch_XXX.png
    └── stage3/epoch_XXX.png
```

Use `--save-every N` and `--vis-every N` to control epoch checkpoint and visualization frequency.

To train only Bed now and add Sofa later:

```bash
python train.py --stage all --data-roots /home/hanwenshuo/code/GraspALL/Data/Bed
```

When Sofa data is ready:

```bash
python train.py --stage all \
  --data-roots /home/hanwenshuo/code/GraspALL/Data/Bed /home/hanwenshuo/code/GraspALL/Data/Sofa
```

## Inference

```bash
python infer.py \
  --data-root /home/hanwenshuo/code/GraspALL/Data/Bed \
  --checkpoint-dir /home/hanwenshuo/code/GraspALL/Model/checkpoints \
  --split test \
  --index 0
```

The output is a JSON object containing the predicted grasp point candidates.

## Notes

- The model uses an open-source friendly UNet-style backbone by default.
- The Retinex module is a lightweight trainable decomposer. If you want exact parity with the paper's cited Retinex backbone, replace `RetinexDecomposer` in `graspall/layers.py`.
- Label masks are converted using the per-frame JSON color-to-class mapping.
- Unknown or `UNLABELLED` classes are mapped to background by default.
