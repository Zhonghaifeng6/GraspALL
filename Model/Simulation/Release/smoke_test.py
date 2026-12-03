"""Short Isaac Sim 4.5 smoke test for the migrated GraspALL environment."""

import argparse
import os
import random
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = RELEASE_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RELEASE_ROOT))
os.chdir(PROJECT_ROOT)

from isaacsim import SimulationApp


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=("bed", "sofa"), default="bed")
    parser.add_argument("--skip-franka", action="store_true")
    parser.add_argument("--skip-garment", action="store_true")
    parser.add_argument("--skip-camera", action="store_true")
    return parser.parse_args()


args = parse_args()
gpu_index = int(os.getenv("GRASPALL_GPU", "0"))
simulation_app = SimulationApp(
    {"headless": True, "active_gpu": gpu_index, "physics_gpu": gpu_index}
)

try:
    import numpy as np

    from isaacsim.core.api import World
    from isaacsim.core.utils.prims import delete_prim
    from pxr import Gf

    if args.scene == "bed":
        from Env_Config.Config.bed_config import Config
    else:
        from Env_Config.Config.sofa_config import Config

    from Env_Config.Garment.Garment import WrapGarment
    from Env_Config.Robot.WrapFranka import WrapFranka
    from Env_Config.Room.Room import Wrap_base, Wrap_basket, Wrap_bed, Wrap_room
    from Env_Config.runtime import configure_gpu_physics

    config = Config()
    asset_paths = [
        config.room_usd_path,
        config.base_layer_usd_path,
        config.basket_usd_path,
        next(iter(config.clothpath.values())),
    ]
    if args.scene == "bed":
        asset_paths.append(config.bed_usd_path)
    missing = [path for path in asset_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing assets: {missing}")
    print("GRASPALL_SMOKE assets=ok", flush=True)

    world = World(backend="torch", device="cpu")
    physics = configure_gpu_physics(world)
    scene = physics._physics_scene
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.8)

    delete_prim("/World/Room")
    room = Wrap_room(
        config.room_position,
        config.room_orientation,
        config.room_scale,
        config.room_usd_path,
        config.room_prim_path,
    )
    delete_prim("/World/Base_Layer")
    base = Wrap_base(
        config.base_layer_position,
        config.base_layer_orientation,
        config.base_layer_scale,
        config.base_layer_usd_path,
        config.base_layer_prim_path,
    )
    if args.scene == "bed":
        delete_prim("/World/Bed")
        support = Wrap_bed(
            config.bed_position,
            config.bed_orientation,
            config.bed_scale,
            config.bed_usd_path,
            config.bed_prim_path,
        )
    else:
        support = room
    basket_position = config.basket1_position
    delete_prim("/World/Basket")
    basket = Wrap_basket(
        basket_position,
        config.basket_orientation,
        config.basket_scale,
        config.basket_usd_path,
        config.basket_prim_path,
    )

    franka = None
    if not args.skip_franka:
        delete_prim("/World/Franka")
        franka = WrapFranka(
            world,
            config.robot_position,
            config.robot_orientation,
            prim_path="/World/Franka",
            robot_name="franka_robot",
        )

    garments = None
    if not args.skip_garment:
        random.seed(0)
        delete_prim("/World/Garment/garment_0")
        garments = WrapGarment(
            world.stage,
            scene,
            1,
            config.clothpath,
            config.garment_position[:1],
            config.garment_orientation[:1],
            config.garment_scale[:1],
        )

    world.reset()
    for _ in range(8):
        world.step(render=True)
    print("GRASPALL_SMOKE world=ok", flush=True)

    if franka is not None:
        position, orientation = franka.get_cur_ee_pos()
        print(f"GRASPALL_SMOKE franka=ok ee={np.asarray(position).tolist()}", flush=True)

    if garments is not None:
        position = garments.get_cur_poses()[0]
        print(f"GRASPALL_SMOKE garment=ok pose={np.asarray(position).tolist()}", flush=True)

    if not args.skip_camera:
        if args.scene == "bed":
            from Env_Config.Camera.Bed_Camera import Bed_Camera

            camera = Bed_Camera(
                camera_position=np.array([3.81309, 1.3071, 3.17045]),
                camera_orientation=np.array([0.0, 0.0, 0.25882, 0.96593]),
                garment_num=1,
            )
        else:
            from Env_Config.Camera.Sofa_Point_Cloud_Camera import Point_Cloud_Camera

            camera = Point_Cloud_Camera(
                camera_position=np.array([0.0, 0.75842, 2.90201]),
                camera_orientation=np.array([0.96593, 0.25882, 0.0, 0.0]),
                garment_num=1,
            )
        if garments is not None:
            camera.set_garment_wrapper(garments)
        camera.initialize(1)
        for _ in range(8):
            world.step(render=True)
        rgb = camera.get_rgb_data()
        depth = camera.get_depth_data()
        if rgb is None or depth is None:
            raise RuntimeError("Camera returned no RGB/depth frame")
        print(
            f"GRASPALL_SMOKE camera=ok rgb={tuple(rgb.shape)} depth={tuple(depth.shape)}",
            flush=True,
        )

    print(f"GRASPALL_SMOKE result=ok scene={args.scene}", flush=True)
finally:
    simulation_app.close()
