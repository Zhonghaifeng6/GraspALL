# GraspALL for Isaac Sim 4.5

This directory contains the Isaac Sim 4.5 migration of the GraspALL Bed and
Sofa environments. Scene coordinates, garment/model behavior, and asset files
remain in the project root; assets are loaded from `GraspALL/Assets`.

The migration keeps one Franka robot and uses the Isaac Sim 4.5 `isaacsim.*`
Python APIs.

## Run

Run from the `GraspALL` project root. `run_python.sh` uses `/isaac-sim/python.sh`
inside the NVIDIA container and falls back to the local `isaacsim_4.5.0`
installation. `ISAAC_PYTHON` can override the launcher.

Install the two packages not bundled with the official 4.5 container:

```bash
Release/run_python.sh -m pip install -r Release/requirements.txt
```

```bash
Release/run_python.sh Release/smoke_test.py --scene bed
Release/run_python.sh Release/smoke_test.py --scene sofa

GRASPALL_HEADLESS=True Release/run_python.sh Release/Env_Eval/bed_eval.py
GRASPALL_HEADLESS=True Release/run_python.sh Release/Env_Eval/sofa_eval.py

Release/run_python.sh Release/Env_Data_Collection/Bed_Data_Collection.py
Release/run_python.sh Release/Env_Data_Collection/Sofa_Data_Collection.py
```

The evaluation scripts continue to read GraspALL PLC2 checkpoints from
`Model_PLC2/checkpoints_100epoch` and write results under the existing `Data`
tree.

## Docker notes

Inside `nvcr.io/nvidia/isaac-sim:4.5.0`, the launcher automatically uses
`/isaac-sim/python.sh`. GPU 2 exposed with `--gpus device=2` becomes CUDA device
0 inside the container, so leave `GRASPALL_GPU` unset there. For a local Isaac
Sim installation with every GPU visible, use `GRASPALL_GPU=2` when GPU 2 is
required.

The official image writes Kit state under `/isaac-sim/kit`. When the container
is started with `--user $(id -u):$(id -g)`, the remaining caches are written
under `/home/hanwenshuo`, not `/root`. Mount the project-specific host cache
directories to these actual container targets:

```bash
-v /home/hanwenshuo/docker_issac_test/cache/kit:/isaac-sim/kit/cache:rw
-v /home/hanwenshuo/docker_issac_test/cache/ov:/home/hanwenshuo/.cache/ov:rw
-v /home/hanwenshuo/docker_issac_test/cache/pip:/home/hanwenshuo/.cache/pip:rw
-v /home/hanwenshuo/docker_issac_test/cache/glcache:/home/hanwenshuo/.cache/nvidia/GLCache:rw
-v /home/hanwenshuo/docker_issac_test/cache/computecache:/home/hanwenshuo/.nv/ComputeCache:rw
-v /home/hanwenshuo/docker_issac_test/logs:/home/hanwenshuo/.nvidia-omniverse/logs:rw
-v /home/hanwenshuo/docker_issac_test/data:/home/hanwenshuo/.local/share/ov/data:rw
-v /home/hanwenshuo/docker_issac_test/documents:/home/hanwenshuo/Documents:rw
```

Add `--shm-size=2g` for Kit/RTX. In this server environment the official image
currently reaches Kit's `app ready` message but does not return from the
`SimulationApp` constructor, even for an empty program. This blocks the full
scene smoke test independently of GraspALL.
