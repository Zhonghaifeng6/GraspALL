# GraspALL: MiT-Native Structural Compensation

This directory is the minimal reproducible implementation of the strongest
paper-inspired GraspALL variant currently validated on SofaTest:

`SegMiF + MiT-B3 + MiT-native PLC/LRL/SRL residual adapter`

The implementation preserves the paper's functional pipeline: low-light
decomposition, illumination-conditioned response libraries, structural and
luminance compensation, and semantic mask prediction. The response libraries
are built in the same MiT feature space used by the SegMiF decoder. The
foreground guidance is predicted by the RGB branch; ground-truth masks are
never provided to the fusion module.

## Contents

- `train_stage1.py`: PLC and luminance response-library training.
- `train_stage2.py`: structural response-library training.
- `train_stage3.py`: MiT-B3 SegMiF residual-adapter training.
- `test_stage1.py`, `test_stage2.py`, `test_stage3.py`: stage-specific evaluation.
- `graspall/`: dataset, PLC, response-library, metric, training utilities,
  and the local GraspALL-adapted MiT/SegMiF modules.
- `tools/create_sofa_test_view.py`: creates a flat SofaTest baseline view.
- `pretrained/README.md`: pretrained encoder requirements.
- `checkpoints/README.md`: optional release checkpoint requirements.

No training logs, visualizations, intermediate epochs, or ablation variants
are included.

## Environment

Use Python 3.10 or newer with a CUDA-enabled PyTorch installation. Install
the remaining packages with:

```bash
cd Model
python -m pip install -r requirements.txt
```

The local SegMiF decoder imports `mmcv` and `timm`; install compatible
versions for the selected PyTorch/CUDA build if they are not already present.

## Data Layout

The commands expect data paths relative to the repository, or explicit paths
passed with `--data-roots`:

```text
data/
  Bed/
  SofaTestModel/Sofa/
```

Each group is valid only when all twelve illumination frames contain RGB,
depth, label, mask/derivable label, and JSON metadata. The standard SofaTest
split uses groups 0--541 for training. Groups 542 onward are reserved for
validation and final testing; incomplete groups are ignored by discovery.

To create the flat view used by external baseline code:

```bash
python tools/create_sofa_test_view.py \
  --data-root data \
  --output-root data/BaselineView_SofaTestModel \
  --train-groups 542
```

## Training From Scratch

Stage 1 learns the PLC and luminance response library. Stage 2 learns the
structural response library from Stage 1. Both save validation-selected
`best` artifacts.

```bash
python train_stage1.py \
  --data-roots data/Bed data/SofaTestModel/Sofa \
  --output-dir outputs/stages --seed 42 --stage1-epochs 50

python train_stage2.py \
  --data-roots data/Bed data/SofaTestModel/Sofa \
  --output-dir outputs/stages --seed 42 --stage2-epochs 50 \
  --stage1-checkpoint best
```

Then train the MiT-native Stage 3. The Stage-3 script calibrates LRL/SRL in
MiT space from the training split and starts from the official MiT-B3 encoder
and U-Retinex initialization.

```bash
python train_stage3.py \
  --source-output-dir outputs/stages \
  --output-dir outputs/mitnative \
  --pretrained pretrained/mit_b3.pth \
  --data-roots data/Bed data/SofaTestModel/Sofa \
  --seed 42 --batch-size 3 --epochs 28 --adapter-max-tokens 576
```

The default run uses AdamW, warmup, cosine decay, gradient clipping, AMP
disabled, and validation-based top-k checkpoint selection. The main
checkpoint is written under `outputs/mitnative/stage3/top3/`.

## Evaluation

Evaluate the complete saved checkpoint on the group-level full test split:

```bash
python evaluate_stage3.py \
  --checkpoint outputs/mitnative/stage3/best/model.pt \
  --data-roots data/Bed data/SofaTestModel/Sofa \
  --split full_test --device cuda:0
```

The equivalent explicit Stage-3 test entry is `python test_stage3.py` with the
same arguments. Stage 1 and Stage 2 can be checked on the validation split:

```bash
python test_stage1.py --checkpoint-dir outputs/stages \
  --data-roots data/Bed data/SofaTestModel/Sofa --split eval
python test_stage2.py --checkpoint-dir outputs/stages \
  --data-roots data/Bed data/SofaTestModel/Sofa --split eval
```

The evaluator reports overall foreground mIoU and separate Bed/Sofa scores.
The full test split must be used only for final reporting, never for model or
checkpoint selection.

## Reference Result

The reference run used seed 42, MiT-B3, 384x384 inputs, and the SofaTest
split. Its best full-test foreground mIoU was 0.8343 at epoch 19, with Bed
0.8229 and Sofa 0.8495. These numbers are provided for reproducibility, not
as a claim that the method improves over every external baseline.

## License and Attributions

GraspALL code is released under Apache-2.0. The local SegMiF/MiT source is
included because it contains GraspALL-specific adaptations. Copyright and
license notices from the upstream projects must be retained when publishing
or redistributing those adapted files. See the cited GraspALL paper and the
SegMiF project documentation for attribution details.
