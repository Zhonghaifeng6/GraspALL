"""
Create Garment_Bed Environment
Include:
    -All components (bed, franka, garment, camera, other helpful parts)
    -Whole Procedure of Project
"""

# Open the Simulation App
import os
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RELEASE_ROOT))
os.chdir(PROJECT_ROOT)

from isaacsim import SimulationApp
gpu_index = int(os.getenv("GRASPALL_GPU", "0"))
simulation_app = SimulationApp(
    {"headless": True, "active_gpu": gpu_index, "physics_gpu": 0, "multi_gpu": False}
)

# ---------------------coding begin---------------------#
import numpy as np
import random
from termcolor import cprint
from isaacsim.core.api import World
from pxr import Gf, UsdGeom
from isaacsim.core.utils.prims import delete_prim
from isaacsim.core.utils.viewports import set_camera_view

from Env_Config.Config.bed_config import Config
from Env_Config.runtime import configure_gpu_physics
from Env_Config.Robot.WrapFranka import WrapFranka
from Env_Config.Room.Room import (
    Wrap_room,
    Wrap_base,
    Wrap_basket,
    Wrap_bed,
)
from Env_Config.Garment.Garment import WrapGarment
from Env_Config.Utils_Project.utils import (
    get_collection_group_id,
    get_unique_filename,
    load_basket_transport_helper,
)
from Env_Config.Utils_Project.Bed_Collision_Group import Collision_Group
from Env_Config.Camera.Bed_Camera import Bed_Camera



class BaseEnv:
    def __init__(
        self,
        random_flag=True,
        model_path=None,
        rgb_flag=False,
        gif_flag=False,
    ):
        # random select retrieve point or not
        self.random_flag = random_flag
        # if not random, load model
        if not self.random_flag:
            self.model_path = model_path
        else:
            self.model_path = None
        # save judge_rgb or not
        self.rgb_flag = rgb_flag
        # save gif or not
        self.gif_flag = gif_flag

        # define the world
        self.world = World(backend="torch", device="cpu")
        self.physics = configure_gpu_physics(self.world)
        set_camera_view(
            eye=[-0.782, 1.914, 2.357],
            target=[5.60, -1.53, 0.5],
            camera_prim_path="/OmniverseKit_Persp",
        )
        # define the stage
        self.stage = self.world.stage

        # define the physics context
        self.scene = self.physics._physics_scene
        # set gravity
        self.scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0.0, -1))
        self.scene.CreateGravityMagnitudeAttr().Set(9.8)

        # get environment config
        self.config = Config()

        # set global light
        # self.scene.sphere_light = rep.create.light(position=[0.19162, 5.82985, -3.58159], rotation=[90.0, 90.0, 0.0], light_type="sphere", intensity=25000)

        # load floating_camera (use this camera to generate point_cloud graph)
        self.camera = Bed_Camera(
                camera_position=np.array([3.81309, 1.3071, 3.17045]),
                camera_orientation=np.array([0.0, 0.0, 0.25882, 0.96593]),
                garment_num=self.config.garment_num,
            )

        self.collection_root = os.getenv("COLLECTION_DIR", str(RELEASE_ROOT / "Data" / "Bed")) + os.sep
        Path(self.collection_root).mkdir(parents=True, exist_ok=True)
        for subdir in ("RGB", "Depth", "Json", "Label"):
            (Path(self.collection_root) / subdir).mkdir(parents=True, exist_ok=True)
        self.collection_group_id = get_collection_group_id(self.collection_root)
        print(f"Bed collection group_id: {self.collection_group_id}")

        delete_prim(f"/World/Franka")
        # load franka
        if os.getenv("GRASPALL_FURNITURE_LABELS") != "1":
            self.franka = WrapFranka(
                self.world,
                self.config.robot_position,
                self.config.robot_orientation,
                prim_path="/World/Franka",
                robot_name="franka_robot",
            )
            UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Franka")).MakeInvisible()

        # delete_prim(f"/World/Basket")
        # self.basket1 = Wrap_basket(
        #     self.config.basket1_position,
        #     self.config.basket_orientation,
        #     self.config.basket_scale,
        #     self.config.basket_usd_path,
        #     self.config.basket_prim_path,
        # )

        # self.basket2 = Wrap_basket(
        #     self.config.basket2_position,
        #     self.config.basket_orientation,
        #     self.config.basket_scale,
        #     self.config.basket_usd_path,
        #     self.config.basket_prim_path,
        # )

        # self.basket3 = Wrap_basket(
        #     self.config.basket3_position,
        #     self.config.basket_orientation,
        #     self.config.basket_scale,
        #     self.config.basket_usd_path,
        #     self.config.basket_prim_path,
        # )

        # self.basket4 = Wrap_basket(
        #     self.config.basket4_position,
        #     self.config.basket_orientation,
        #     self.config.basket_scale,
        #     self.config.basket_usd_path,
        #     self.config.basket_prim_path,
        # )

        delete_prim(f"/World/Bed")
        self.bed = Wrap_bed(
            self.config.bed_position,
            self.config.bed_orientation,
            self.config.bed_scale,
            self.config.bed_usd_path,
            self.config.bed_prim_path,
        )

        delete_prim(f"/World/Base_Layer")
        # load base_layer
        self.base_layer = Wrap_base(
            self.config.base_layer_position,
            self.config.base_layer_orientation,
            self.config.base_layer_scale,
            self.config.base_layer_usd_path,
            self.config.base_layer_prim_path,
        )
        UsdGeom.Imageable(
            self.stage.GetPrimAtPath(self.config.base_layer_prim_path)
        ).MakeInvisible()

        delete_prim(f"/World/Room")
        self.room = Wrap_room(
            self.config.room_position,
            self.config.room_orientation,
            self.config.room_scale,
            self.config.room_usd_path,
            self.config.room_prim_path,
        )

        for i in range(self.config.garment_num):
            delete_prim(f"/World/Garment/garment_{i}")

        self.config.garment_num = random.choices([2, 3, 4], [0.2, 0.5, 0.3])[0]
        print(f"garment_num: {self.config.garment_num}")

        # load garment
        self.garments = WrapGarment(
            self.stage,
            self.scene,
            self.config.garment_num,
            self.config.clothpath,
            self.config.garment_position,
            self.config.garment_orientation,
            self.config.garment_scale,
        )

        # # 新增：将衣物对象传递给相机
        self.camera.set_garment_wrapper(self.garments)

        self.garment_index = [True] * self.config.garment_num

        for i in range(25):
            self.world.step(
                render=True
            )  # render the world to wait the garment disappear

        load_basket_transport_helper(self.world)

        # # create collision group
        self.collision = Collision_Group(self.stage)

        # add obstacle to franka's rmpflow motion, in case that franka can avoid collision with washing machine smartly
        # for obstacle in obstacle_list:
        #     self.franka.add_obstacle(obstacle)
        # print("collision add successfully")

        self.world.reset()
        cprint("world load successfully", "green", on_color="on_green")

        # -------------------initialize world------------------- #

        # initialize camera
        self.camera.initialize(self.config.garment_num)
        cprint("camera initialize successfully", "green")

        # transport garment
        self.garment_transportation()

        cprint("garment transportation finish!", "green")

        for garment in self.garments.garment_group:
            garment.particle_material.set_friction(0.35)
            garment.particle_material.set_damping(14.0)

        # delete helper
        delete_prim(f"/World/transport_helper/transport_helper_1")
        delete_prim(f"/World/transport_helper/transport_helper_2")
        delete_prim(f"/World/transport_helper/transport_helper_3")
        delete_prim(f"/World/transport_helper/transport_helper_4")
        delete_prim(f"/World/transport_helper/transport_helper_5")

        # set franka to initial position
        # self.franka.return_to_initial_position(self.config.initial_position)

        cprint("world ready!", "green", on_color="on_green")

    def garment_transportation(self):
        """
        Let the clothes float into the washing machine
        by changing the direction of gravity.
        """
        # change gravity direction
        self.scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1))
        self.scene.CreateGravityMagnitudeAttr().Set(15)
        for i in range(150):
            if not simulation_app.is_running():
                simulation_app.close()
            simulation_app.update()

    def pick_whole_procedure(self):
        if os.getenv("GRASPALL_FURNITURE_LABELS") == "1":
            from furniture_labels import capture
            capture(self, "bed")
            simulation_app.close()
            return


        # for i in range(1000000):
        #         self.world.step(
        #             render=True
        #         )
        # self.camera.get_rgb_graph(
        #         save_path="Data/GraspALL/rgb/bed"
        #     )

        # for i in range(10000):
        #         self.world.step(
        #             render=True
        #         )

        # print("当前场景中的衣物类别：")
        # for i, category in enumerate(self.garments.get_garment_categories()):
        #     print(f"Garment {i}: {category}")

        # # self.camera.get_rgb_graph(save_path="Data/GraspALL/Bed/", light_intensity="1")
        # for i in range(50):
        #         self.world.step(
        #             render=True
        #         )

        # self.camera.get_rgb_graph(save_path="Data/GraspALL/Bed/", light_intensity="1")
        # print("原始光强")


        sphere_light_prim = self.stage.GetPrimAtPath("/World/Room/Room/SphereLight")
        print("sphere_light_prim", sphere_light_prim)
        sphere_light_prim.GetAttribute('inputs:intensity').Set(12000)
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_sem_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_depth_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        print("原始光强")

        sphere_light_prim.GetAttribute('inputs:intensity').Set(9000)
        print("改变光强1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="2")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(6000)
        print("改变光强2")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="3")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(5000)
        print("改变光强3")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="4")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(4000)
        print("改变光强4")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="5")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(3000)
        print("改变光强5")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="6")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(2000)
        print("改变光强6")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="7")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(1500)
        print("改变光强7")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="8")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(1000)
        print("改变光强8")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="9")
        for i in range(20):
                self.world.step(
                    render=True
                )

        sphere_light_prim.GetAttribute('inputs:intensity').Set(700)
        print("改变光强9")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="10")
        for i in range(20):
                self.world.step(
                    render=True
                )
        sphere_light_prim.GetAttribute('inputs:intensity').Set(500)
        print("改变光强10")
        for i in range(20):
                self.world.step(
                    render=True
                )

        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="11")
        for i in range(20):
                self.world.step(
                    render=True
                )


        sphere_light_prim.GetAttribute('inputs:intensity').Set(300)
        print("改变光强11")
        for i in range(20):
                self.world.step(
                    render=True
                )

        self.camera.get_rgb_graph(save_path=self.collection_root, count=self.collection_group_id, light_intensity="12")
        for i in range(20):
                self.world.step(
                    render=True
                )


        for i in range(20):
                self.world.step(
                    render=True
                )
        # for i in range(10000):
        #         self.world.step(
        #             render=True
        #         )
        simulation_app.close()


if __name__ == "__main__":

    # random_flag = sys.argv[1] == "True"
    # if not random_flag:
    #     model_path = sys.argv[2]
    # else:
    #     model_path = None
    # rgb_flag = sys.argv[3] == "True"
    # gif_flag = sys.argv[4] == "True"

    if os.getenv("GRASPALL_FURNITURE_LABELS") == "1":
        seed = int(os.getenv("GRASPALL_SEED", "0"))
        random.seed(seed)
        np.random.seed(seed)

    env = BaseEnv(
        # random_flag=random_flag,
        # model_path=model_path,
        # rgb_flag=rgb_flag,
        # gif_flag=gif_flag,
    )

    env.pick_whole_procedure()

    # if env.gif_flag:
    #     env.recording_camera.create_gif(
    #         save_path=get_unique_filename("Data/Basket/Retrieve/gif/animation", ".gif")
    #     )

    # while simulation_app.is_running():
    #     simulation_app.update()

    env.world.clear_instance()


# ---------------------coding ending---------------------#

# Close the Simulation App
simulation_app.close()
