# GraspALL: Simulation, Grasping, and Data Collection Add-on

This package provides supplementary code for bed and sofa simulation scenes, Franka robot control, garment physics, cameras, data collection, and closed-loop grasping. It was assembled from two local source directories supplied by the authors. The original directories were left unchanged.

**Validation status:** Passing static source checks does not establish that the simulation works at runtime. The required assets and checkpoints compatible with the simulation model are currently missing, so this package is not ready to run out of the box. The instructions below describe the workflow once those resources are available. Reproduction of the results reported in the paper has not been verified.

## 1. Relationship to the Released Perception Code

The released perception code resides in `graspall/` at the repository root. This add-on retains `Model_PLC2/graspall/`, which is required by the simulation. The evaluation scripts prepend this directory to the Python search path and therefore use the simulation-specific model implementation.

The two implementations are not directly interchangeable. The simulation imports `GraspALLOnlineInferencer`, whereas the released package does not include `inference.py`. The simulation loads `stage3_model.pt`, whereas the public checkpoint documentation lists `stage3/best/model.pt`. The model implementations also differ. **Renaming a checkpoint file is not sufficient to make it compatible.**

Using the released perception model to control the robot requires an online inference adapter and validation of class ordering, image preprocessing, depth units, and pixel-coordinate mapping. This adapter is not included in this add-on.

We recommend keeping this package in a separate supplementary directory. When integrating it into an existing repository, add its directories while preserving the existing root-level `graspall/`, training scripts, and requirements files. Merge the README content before committing the integration.

## 2. Directory Layout and Versions

| Path | Purpose |
|---|---|
| `Release/` | Port to Isaac Sim 4.5.0; used throughout the main workflow below. |
| `Env_Config/`, `Env_Data_Collection/`, `Env_Eval/` | Original Isaac Sim 2023.1.1 code, retained for reference. |
| `Model_PLC2/` | Legacy perception model, online inference, depth-based grasp-point search, and associated training code required by the simulation. |
| `Model/tools/` | Semantic-mask-to-class-label conversion utilities. |
| `Model/`, `Model_Train/` | Historical PointNet auxiliary models and training code. Some entry points still have missing dependencies and are outside the bed/sofa workflow described below. |
| `archive/config_fragments/` | Original Python configuration fragments that are not standalone scripts, preserved as text files. |
| `prepare_local.py` | Migrates historical local paths; run it after relocating the project. |

Do not mix the two Isaac API versions in a single process. Equivalence between the original and ported code in terms of physics behavior and paper metrics has not been verified.

## 3. Required Assets and Checkpoints

Place `Assets/` at the project root. Preserve all relative USD dependencies, textures, and material directories; copying only the top-level USD files is insufficient.

```text
Assets/
  Scene/basket_scene/scene.usd
  Scene/sofa_scene/scene.usd
  Robot_Base/base.usd
  Robot_Base/base_layer.usd
  Basket/basket.usd
  Bed/Bed.usd
  Sofa/sofa.usd
  Robot/franka.usd
  Garment_New/<class>/<garment_file>.usd
```

For the complete garment list, see `clothpath` in `Release/Env_Config/Config/{bed,sofa}_config.py`. The complete robot assets may be available through Isaac's built-in asset service; the layout above shows the local fallback.

The supplied source directories contain neither `Assets/` nor the `assets_non_garment.tar.gz` archive mentioned in the previous README. No verified asset download link is currently available. The authors will need to publish the assets separately or provide an authorized way to obtain them.

Closed-loop grasping also requires checkpoints compatible with **Model_PLC2**:

```text
Model_PLC2/checkpoints_100epoch/
  config.json
  stage1/best/    # Requires stage1_model.pt, plc.pt, and luminance_library.pt
  stage2/best/    # Requires stage2_model.pt and structural_library.pt
  stage3/best/stage3_model.pt
```

If a `best/` directory does not exist, the loader falls back to the corresponding stage directory. See `load_stage1` and `load_stage2` in `Model_PLC2/graspall/model.py` for the required Stage 1 and Stage 2 files. Stage 2 requires `structural_library.pt` even when a `state_dict` is available. Do not create empty `best/` directories, as they can prevent the loader from finding files in the stage directories.

The checkpoint README in the released perception code is an inventory only; the large Stage 2 and Stage 3 checkpoints listed there are not included.

## 4. Environment Setup

The following Bash commands assume **Linux, an NVIDIA GPU, and an existing Isaac Sim 4.5.0 installation**. Windows was used only to organize this package; native Windows simulation has not been tested. Configure the driver and GPU according to the official installation requirements for your chosen Isaac Sim version. Avoid replacing Isaac Sim's bundled `torch` and `torchvision` packages with versions from a general-purpose Python environment without first checking compatibility.

```bash
cd /path/to/GraspALL_simulation_addon
export ISAAC_PYTHON=/path/to/isaac-sim-4.5.0/python.sh
chmod +x Release/run_python.sh Release/Env_Data_Collection/*.sh
python3 prepare_local.py
bash Release/run_python.sh -m pip install -r requirements-simulation.txt
bash Release/run_python.sh -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`prepare_local.py` rewrites historical root paths within the project. Pointing its `--source-root` option to a source directory without assets will not supply the missing data. If you have a complete original environment, this option can link local assets, data, and checkpoints. Symbolic links are not a substitute for distributing the actual resources in a public release.

Inside a container, you can set `ISAAC_PYTHON=/isaac-sim/python.sh`. `GRASPALL_GPU` specifies the GPU index visible to the current process; use `0` in most cases when only one GPU is exposed.

## 5. Validate the Scenes

Once the assets are available, run the scene smoke tests, which do not require model checkpoints:

```bash
bash Release/run_python.sh Release/smoke_test.py --scene bed
bash Release/run_python.sh Release/smoke_test.py --scene sofa
```

Inspect the world, Franka, garment, and camera status in the `GRASPALL_SMOKE` output, and confirm that the scripts exit without exceptions. For troubleshooting, use `--skip-franka`, `--skip-garment`, or `--skip-camera`. A test that skips a component does not validate the complete scene. All external references in the USD assets must also resolve correctly.

## 6. Data Collection

Each run collects a new scene group with RGB images under 12 lighting conditions. Semantic and depth data are collected primarily under the first lighting condition and shared across the group's remaining images. A separate depth file is therefore not expected for every lighting condition.

```bash
bash Release/run_python.sh Release/Env_Data_Collection/Bed_Data_Collection.py
bash Release/run_python.sh Release/Env_Data_Collection/Sofa_Data_Collection.py True None True False
```

The sofa script takes four positional arguments in this order: `random_flag model_path rgb_flag gif_flag`. Use `True None True False` for random data collection. The bed script uses the defaults in its source code and does not accept the same positional arguments. Running the sofa command without arguments, as shown in the previous Release README, causes an index error.

For batch collection:

```bash
COLLECT_EPOCH=10 bash Release/Env_Data_Collection/Bed_Data_Collection.sh
COLLECT_EPOCH=10 bash Release/Env_Data_Collection/Sofa_Data_Collection.sh
```

The Isaac Sim 4.5 implementation writes to `Release/Data/Bed/` and `Release/Data/Sofa/`, with `RGB/`, `Depth/`, `Label/`, and `Json/` subdirectories. Check that filenames correspond to the same group ID, that each group contains RGB images for all 12 lighting conditions, and that depth values and semantic mappings are valid. The JSON files already included in the package are historical examples, not a complete dataset or evidence of a successful collection run with this package.

### Label Conversion Required Before Training

The collector writes RGB-colored semantic images to `Label/`, whereas training requires single-channel class-index labels. The legacy `Model/tools/convert_masks_to_labels.py` reads from `Mask/` by default and expects JSON keys formatted as RGBA tuples. The current collector instead saves Isaac's `idToLabels` mapping. Running the conversion command from the previous README without adapting this interface may produce no output or labels containing only background pixels.

This add-on preserves the original collection behavior and does not infer a color mapping. Before using Section 7, the following interface needs to be implemented and validated:

- Save the raw semantic ID arrays together with `idToLabels`.
- Map semantic IDs to single-channel `uint8` labels using the class order in `Model_PLC2/graspall/config.py`.
- If colored semantic images are needed, save them separately under `Mask/` without overwriting the class-index labels.
- Check label values, the proportion of non-background pixels, image dimensions, and group IDs across RGB, depth, and label files. Visually inspect overlays for a sample of the data.

The current workflow supports scene and collection validation once assets are supplied, and grasping once compatible checkpoints are supplied. **Retraining from newly collected data still requires the label-conversion interface described above.**

## 7. Optional: Training and Offline Evaluation

Use the commands in this section only after fixing and validating the label interface in Section 6. Skip this section if compatible checkpoints are already available. To train the simulation-specific model from collected data, install `Model_PLC2/requirements.txt` in a separate Python 3.10 environment to avoid modifying Isaac Sim's bundled PyTorch installation.

```bash
python -m pip install -r Model_PLC2/requirements.txt
python Model_PLC2/train.py --stage all --data-roots Release/Data/Bed Release/Data/Sofa --output-dir Model_PLC2/checkpoints_100epoch
python Model_PLC2/evaluate_stage3.py --checkpoint-dir Model_PLC2/checkpoints_100epoch --split test
```

Before training, use `--help` to review the dataset split options and check the number of available samples. The default dataset size, input resolution, and network architecture do not guarantee reproduction of the paper's results. Small collections are intended to validate the workflow and may not contain enough samples for the default splits.

Avoid overwriting checkpoints you want to retain. If you use a different output directory, update `BaseEnv(model_path=...)` in the evaluation entry point accordingly.

## 8. Closed-Loop Grasping

Confirm that all compatible checkpoints are available, then run:

```bash
GRASPALL_HEADLESS=True bash Release/run_python.sh Release/Env_Eval/bed_eval.py
GRASPALL_HEADLESS=True bash Release/run_python.sh Release/Env_Eval/sofa_eval.py
```

Set `GRASPALL_HEADLESS=False` when a desktop display is available. The pipeline performs the following steps:

1. Create the scene and garments.
2. Allow the physics simulation to settle.
3. Acquire RGB-D observations.
4. Segment the garments and generate candidate grasp points.
5. Convert pixel coordinates to world coordinates.
6. Execute the Franka approach, grasp, and placement motions.
7. Record success and class statistics.

Grasp assistance mechanisms such as `AttachmentBlock` are retained from the source implementation. Their presence does not establish that realistic mechanical gripping behavior has been validated.

Results are written by default to `Data/GraspALL/Bed/Result/` and `Data/GraspALL/Sofa/Result/`, including scene-event JSONL files and `fetch_result.txt`. Visualizations are saved in the corresponding `Affordance/` directories. GIF generation requires enabling `gif_flag` in the source code. These paths are under the root-level `Data/` directory, which differs from the collection output directory, `Release/Data/`.

The scripts currently instantiate `BaseEnv()` directly in their main entry points and do not provide a full `argparse` interface. To change the model, log directory, grasp thresholds, or other settings, edit the constructor arguments at the end of the relevant file and check that version's `__init__` signature. Use only command-line options implemented by the scripts.

For each experiment, record the environment version, GPU, checkpoint SHA256 hashes, configuration, random seed, and runtime logs. Interpret task outcomes using the physical-grasp, class, and scene-clearing conditions recorded in the JSONL files. These outcomes should not be treated directly as the aggregate success rate reported in the paper.

## 9. Original Isaac Sim 2023.1.1 Workflow

Use a separate Isaac Sim 2023.1.1 installation and launch its Python interpreter from the project root. Do not use `Release/run_python.sh` to select the 4.5 environment for this workflow.

```bash
export ISAAC_PYTHON=/path/to/isaac-sim-2023.1.1/python.sh
python3 prepare_local.py
"$ISAAC_PYTHON" Env_Data_Collection/Bed_Data_Collection.py
"$ISAAC_PYTHON" Env_Data_Collection/Sofa_Data_Collection.py True None True False
"$ISAAC_PYTHON" Env_Eval/bed_eval.py
"$ISAAC_PYTHON" Env_Eval/sofa_eval.py
```

Refer to the original source code for legacy data paths and arguments; do not assume that the 4.5 data layout applies to the older version. Historical auxiliary tasks, including washing-machine scenarios, require additional models and assets. This README does not claim that those workflows are fully runnable.

## 10. Troubleshooting and Validation Limits

| Issue | Suggested action |
|---|---|
| `IndexError: sys.argv` | Supply all four positional arguments to the sofa collection script. |
| Missing USD files or textures | Check capitalization in `Assets/`, relative references, and every garment path listed in the configuration. |
| `No module named isaacsim` or `omni.isaac` | Use the appropriate Isaac Sim Python interpreter and avoid mixing version-specific entry points. |
| Missing `GraspALLOnlineInferencer` | Check whether Python loaded the released root-level package instead. Preserve the evaluation scripts' search-path priority for `Model_PLC2`. |
| Incompatible `state_dict` keys or tensor shapes | Verify that the model implementation and checkpoint versions match. Renaming files will not resolve this. |
| Kit stalls at `app ready` | The previous Release README documented a server issue in which the `SimulationApp` constructor did not return. This historical issue has not been reproduced during preparation of this package. Run a standalone minimal `SimulationApp` example first to distinguish installation problems from scene problems. |

A script exiting successfully does not establish reproduction of the paper's results. At a minimum, record separate outcomes for the bed and sofa smoke tests, data collection, label conversion, checkpoint loading, and complete grasping runs.

Before public release, the authors should add a formal `LICENSE`, third-party asset license information, checkpoint and asset download links, and the paper citation. This package does not select a license on the authors' behalf or supply unverified publication metadata.
