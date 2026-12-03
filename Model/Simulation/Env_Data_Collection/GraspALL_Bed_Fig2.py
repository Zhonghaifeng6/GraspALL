"""
Create Garment_WashMachine Environment
Include:
    -All components (wash_machine, franka, garment, camera, other helpful parts)
    -Whole Procedure of Project
"""

# Open the Simulation App
import os
import sys
from omni.isaac.kit import SimulationApp
sys.path.append(os.getcwd())
simulation_app = SimulationApp({"headless": False})

# ---------------------coding begin---------------------#
import numpy as np
import omni.replicator.core as rep
import threading
import time
import random
import copy
from termcolor import cprint
from omni.isaac.core import World
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from omni.physx import acquire_physx_interface
from pxr import UsdGeom, UsdLux, Sdf, Gf, Vt, Usd, UsdPhysics, PhysxSchema
from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
from omni.isaac.sensor import Camera
from omni.kit.viewport.utility import get_active_viewport
from omni.isaac.core.utils.prims import delete_prim, set_prim_visibility
from omni.isaac.core.utils.viewports import set_camera_view

from Env_Config.Config.basket_config import Config
from Env_Config.Robot.WrapFranka import WrapFranka
from Env_Config.Room.Room import (
    Wrap_room,
    Wrap_base,
    Wrap_basket,
    Wrap_chair,
    Wrap_wash_machine,
    Wrap_bed,
)
from Env_Config.Garment.Garment import WrapGarment, Garment
from Env_Config.Utils_Project.utils import (
    get_unique_filename,
    basket_judge_final_poses,
    record_success_failure,
    write_ply,
    write_ply_with_colors,
    load_basket_transport_helper,
)
# from Env_Config.Utils_Project.Basket_Collision_Group import Collision_Group
from Env_Config.Utils_Project.Bed_Collision_Group import Collision_Group
from Env_Config.Utils_Project.AttachmentBlock import AttachmentBlock
from Env_Config.Camera.Basket_Point_Cloud_Camera import Point_Cloud_Camera
from Env_Config.Camera.Recording_Camera import Recording_Camera
import Env_Config.Utils_Project.utils as util


class BaseEnv:
    def __init__(self):
        # random select retrieve point or not
        # self.random_flag = random_flag
        # # if not random, load model
        # if not self.random_flag:
        #     self.model_path = model_path
        # else:
        #     self.model_path = None
        # # save judge_rgb or not
        # self.rgb_flag = rgb_flag
        # # save gif or not
        # self.gif_flag = gif_flag

        # define the world
        self.world = World(backend="torch", device="cpu")
        set_camera_view(
            eye=[-0.782, 1.914, 2.357],
            target=[5.60, -1.53, 0.5],
            camera_prim_path="/OmniverseKit_Persp",
        )
        physx_interface = acquire_physx_interface()
        physx_interface.overwrite_gpu_setting(1)  # garment render request

        # define the stage
        self.stage = self.world.stage

        # define the physics context
        self.scene = self.world.get_physics_context()._physics_scene
        # set gravity
        self.scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0.0, -1))
        self.scene.CreateGravityMagnitudeAttr().Set(9.8)

        # set default_ground
        # self.world.scene.add_default_ground_plane()

        # get environment config
        self.config = Config()

        # set global light
        # self.scene.sphere_light = rep.create.light(position=[0.19162, 5.82985, -3.58159], rotation=[90.0, 90.0, 0.0], light_type="sphere", intensity=25000)

        # load recording_camera (use this camera to generate gif)
        self.recording_camera = Recording_Camera(
            self.config.recording_camera_position,
            self.config.recording_camera_orientation,
        )

        # load floating_camera (use this camera to generate point_cloud graph)

        self.point_cloud_camera = Point_Cloud_Camera(
            camera_position=np.array([3.81309, 1.3071, 3.17045]),
            camera_orientation=np.array([0.0, 0.0, 0.25882, 0.96593]),
            garment_num=self.config.garment_num,
        )
       

        delete_prim(f"/World/Franka")
        # load franka
        # self.franka = WrapFranka(
        #     self.world,
        #     self.config.robot_position,
        #     self.config.robot_orientation,
        #     prim_path="/World/Franka",
        #     robot_name="franka_robot",
        # )

        delete_prim(f"/World/Basket")
        self.basket1 = Wrap_basket(
            self.config.basket1_position,
            self.config.basket_orientation,
            self.config.basket_scale,
            self.config.basket_usd_path,
            self.config.basket_prim_path,
        )

        self.basket2 = Wrap_basket(
            self.config.basket2_position,
            self.config.basket_orientation,
            self.config.basket_scale,
            self.config.basket_usd_path,
            self.config.basket_prim_path,
        )

        self.basket3 = Wrap_basket(
            self.config.basket3_position,
            self.config.basket_orientation,
            self.config.basket_scale,
            self.config.basket_usd_path,
            self.config.basket_prim_path,
        )

        self.basket4 = Wrap_basket(
            self.config.basket4_position,
            self.config.basket_orientation,
            self.config.basket_scale,
            self.config.basket_usd_path,
            self.config.basket_prim_path,
        )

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

        self.config.garment_num = 5
        # self.config.garment_num = 1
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
        self.point_cloud_camera.set_garment_wrapper(self.garments)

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

        # print("--------------------------------------")
        # print("ramdom pick point:", self.random_flag)
        # if not self.random_flag:
        #     print("model path:", self.model_path)
        # print("save rgb:", self.rgb_flag)
        # print("save gif:", self.gif_flag)

        cprint("world load successfully", "green", on_color="on_green")

        # -------------------initialize world------------------- #

        # initialize camera
        self.point_cloud_camera.initialize(self.config.garment_num)

        # self.recording_camera.initialize()

        cprint("camera initialize successfully", "green")

        # # begin to record gif
        # gif_generation_thread = threading.Thread(
        #     target=self.recording_camera.get_rgb_graph
        # )
        # if self.gif_flag:
        #     gif_generation_thread.start()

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

        # # set franka to initial position
        # self.franka.return_to_initial_position(self.config.initial_position)

        # self.create_attach_block()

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



        print("当前场景中的衣物类别：")
        for i, category in enumerate(self.garments.get_garment_categories()):
            print(f"Garment {i}: {category}")
    


        sphere_light_prim = self.stage.GetPrimAtPath("/World/Room/Room/SphereLight")
        print("sphere_light_prim", sphere_light_prim)
        sphere_light_prim.GetAttribute('inputs:intensity').Set(12000)
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.point_cloud_camera.get_sem_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="1")
        for i in range(20):
                self.world.step(
                    render=True
                )
        self.point_cloud_camera.get_depth_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="1")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="2")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="3")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="4")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="5")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="6")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="7")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="8")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="9")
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
        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="10")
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

        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="11")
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

        self.point_cloud_camera.get_rgb_graph(save_path="Data/GraspALL/Bed-Fig2/", light_intensity="12")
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


    env = BaseEnv()

    env.pick_whole_procedure()


    env.world.clear_instance()


# ---------------------coding ending---------------------#

# Close the Simulation App
simulation_app.close()
