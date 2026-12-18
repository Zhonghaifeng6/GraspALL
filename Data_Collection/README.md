# Isaac Sim 4.5.0 data collection

The Bed and Sofa collectors record the same cloth layout at 12 lighting levels. The collector settles the cloth and pauses physics, then renders and reads each light independently. A batch group is accepted when all RGB-D frames are present, semantic IDs and depth agree across lighting levels, and the per-frame JSON reproduces the saved semantic IDs.

## Setup

Run the commands below from this directory. Set `ISAAC_PYTHON` to the absolute path of the Isaac Sim 4.5.0 `python.sh`. Download the simulation assets so that `Assets/Garment` and `Assets/Scene` are both present. The garment assets must include the single-mesh fixes for `Socks8.usd` and `Socks9.usd`.

```bash
export ISAAC_PYTHON=/path/to/isaac-sim/python.sh
hf download Hwsss/GraspALL-Asset --repo-type dataset --include 'Assets/**' --local-dir .
"$ISAAC_PYTHON" -m pip install -r requirements.txt
```

## Capture

First capture one layout per scene as a smoke test. These commands target a single GPU. Set both GPU variables to the selected host GPU index.

```bash
export CUDA_VISIBLE_DEVICES=0 GRASPALL_GPU=0 GRASPALL_FURNITURE_LABELS=1 GRASPALL_SEED=4
COLLECTION_DIR="$PWD/output/smoke/Bed" "$ISAAC_PYTHON" Release/Env_Data_Collection/Bed_Data_Collection.py
COLLECTION_DIR="$PWD/output/smoke/Sofa" "$ISAAC_PYTHON" Release/Env_Data_Collection/Sofa_Data_Collection.py True None True False
```

Run the batch scheduler with Python and NumPy/Pillow available. It validates the two smoke layouts before starting the batch and resumes using existing success records in the output directory.

```bash
python furniture_batch.py output --isaac-python "$ISAAC_PYTHON" --gpus 0 --per-gpu 1 --groups 500
```

Each accepted scene folder contains `RGB`, `Depth`, `Label` (RGBA), `LabelID` (fixed IDs) and `Json` (per-frame color-to-class mapping). The fixed IDs are background (0), eight garment classes (1–8), bed (9) and sofa (10). The batch root contains `classes.json` and `progress.json`.
