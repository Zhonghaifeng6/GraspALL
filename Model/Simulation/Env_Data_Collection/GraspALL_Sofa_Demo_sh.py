### HWS注释1，以下代码测试录制Gif和代码
"""
Create Garment_Sofa Environment
Include:
    -All components (sofa, franka, garment, camera, other helpful parts)
    -Whole Procedure of Project
"""

# Open the Simulation App
import os
import sys
from omni.isaac.kit import SimulationApp
sys.path.append(os.getcwd())

# 在文件开头 imports 之后（或紧接 simulation_app 创建后）加入：
import argparse

# 如果你希望用命令行参数覆盖环境变量，可以解析一个可选参数
parser = argparse.ArgumentParser()
parser.add_argument("--light_intensity", type=int, default=None,
                    help="Optional: override light intensity (will override LIGHT_INTENSITY env var)")
parser.add_argument("--gif_flag", type=str, default=None,
                    help="Optional: override GIF flag ('True' or 'False')")
# parse only known args so rest of script unaffected
args, _ = parser.parse_known_args()

# read environment variables (fallback default 6000)
ENV_LIGHT = os.environ.get("LIGHT_INTENSITY")
try:
    ENV_LIGHT = int(ENV_LIGHT) if ENV_LIGHT is not None else None
except ValueError:
    print("WARNING: LIGHT_INTENSITY environment variable not an int; falling back to default 6000")
    ENV_LIGHT = None

# final intensity selection: precedence: cmdline arg > env var > default 6000
LIGHT_INTENSITY = args.light_intensity if args.light_intensity is not None else (ENV_LIGHT if ENV_LIGHT is not None else 6000)

# gif flag from env or args
ENV_GIF = os.environ.get("GIF_FLAG")
if args.gif_flag is not None:
    GIF_FLAG = True if args.gif_flag.lower() in ("1", "true", "yes") else False
elif ENV_GIF is not None:
    GIF_FLAG = True if ENV_GIF.lower() in ("1", "true", "yes") else False
else:
    GIF_FLAG = False  # default as before

simulation_app = SimulationApp({"headless": True})

# ---------------------coding begin---------------------#
import numpy as np
import omni.replicator.core as rep
import threading
import time
import random
from termcolor import cprint
from omni.isaac.core import World
from omni.kit.async_engine import run_coroutine
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from omni.physx import acquire_physx_interface
from pxr import UsdGeom, UsdLux, Sdf, Gf, Vt, Usd, UsdPhysics, PhysxSchema
from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
from omni.isaac.sensor import Camera
from omni.kit.viewport.utility import get_active_viewport
from omni.isaac.core.utils.prims import delete_prim, set_prim_visibility
import omni.isaac.core.utils.prims as prims_utils
from omni.isaac.core.utils.viewports import set_camera_view

from Env_Config.Config.sofa_config import Config
from Env_Config.Robot.WrapFranka import WrapFranka
from Env_Config.Room.Room import Wrap_room, Wrap_base, Wrap_basket
from Env_Config.Garment.Garment import WrapGarment, Garment
from Env_Config.Utils_Project.utils import (
    get_unique_filename,
    sofa_judge_final_poses,
    write_ply,
    write_ply_with_colors,
    load_sofa_transport_helper,
)
# from Env_Config.Utils_Project.Sofa_Collision_Group import Collision_Group
from Env_Config.Utils_Project.Sofa_Collision_Group import Collision_Group
from Env_Config.Utils_Project.AttachmentBlock import AttachmentBlock
from Env_Config.Camera.Sofa_Point_Cloud_Camera import Point_Cloud_Camera
from Env_Config.Camera.Recording_Camera import Recording_Camera
import Env_Config.Utils_Project.utils as util
import copy
import time

class BaseEnv:
    def __init__(
        self,
        random_flag=True,
        model_path=None,
        rgb_flag=False,
        gif_flag=False,
    ):
        # define the world
        self.world = World(backend="torch", device="cpu")

        set_camera_view(
            eye=[-2.0, 1.1, 1.8],
            target=[0.0, 1.7, 0.2],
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
        self.world.scene.add_default_ground_plane()

        # get environment config
        self.config = Config()

        self.sphere_light = rep.create.light(
            position=[-0.03302, 0.00152, 2.72151],
            rotation=[90.0, 90.0, 0.0],
            light_type="sphere",
            intensity=LIGHT_INTENSITY,
        )
        
        self.point_cloud_camera = Point_Cloud_Camera(
                camera_position=np.array([0.0, 0.75842, 2.90201]),
                # camera_orientation=np.array([0.0, 40.0, 90.0]),
                camera_orientation=np.array([0.96593, 0.25882,0.0, 0.0]),
                garment_num=self.config.garment_num,
            )

        self.recording_camera = Recording_Camera(
            camera_position=np.array([2.84108, -0.18312, 2.46482]),
            camera_orientation=np.array([0.75, 0.43301, 0.25, 0.43301]),
        )
        
        # load franka
        self.franka = WrapFranka(
            self.world,
            self.config.robot_position,
            self.config.robot_orientation,
            prim_path="/World/Franka",
            robot_name="franka_robot",
        )

        # load base_layer
        self.base_layer = Wrap_base(
            self.config.base_layer_position,
            self.config.base_layer_orientation,
            self.config.base_layer_scale,
            self.config.base_layer_usd_path,
            self.config.base_layer_prim_path,
        )

        self.basket1 = Wrap_basket(
            self.config.basket1_position,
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

        # load room
        self.room = Wrap_room(
            self.config.room_position,
            self.config.room_orientation,
            self.config.room_scale,
            self.config.room_usd_path,
            self.config.room_prim_path,
        )

        for i in range(self.config.garment_num):
            delete_prim(f"/World/Garment/garment_{i}")

        self.config.garment_num = 3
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
        print("self.garments", self.garments)

        # # 新增：将衣物对象传递给相机
        self.point_cloud_camera.set_garment_wrapper(self.garments)

        self.garment_index = [True] * self.config.garment_num

        load_sofa_transport_helper(self.world)

        # create collision group
        self.collision = Collision_Group(self.stage)

        # 新增：篮子分类追踪
        self.basket_categories = {
            1: None,  # 篮子1存储的类别
            2: None   # 篮子2存储的类别
        }
        
        # 新增：已抓取衣物的记录
        self.picked_garments = []  # 列表，存储 (index, category) 元组
        
        # 定义篮子放置位置
        # self.basket_positions = {
        #     1: [0.58, 1.22, 0.95],   # 篮子1的放置点
        #     2: [-0.70, 1.22, 0.95]   # 篮子2的放置点
        # }

        self.basket_positions = {
            1: [0.59, 1.22, 0.95],   # 篮子2的放置点2: [-0.70, 1.22, 0.95]   # 篮子2的放置点
            2: [-0.59, 1.22, 0.95]   # 篮子1的放置点
        }
        
        # 定义抓取前的初始点
        self.initial_grasp_point = [0.0, 1.85, 0.95]

        self.world.reset()

        # -------------------initialize world------------------- #

        # # initialize camera
        self.point_cloud_camera.initialize(self.config.garment_num)
        self.recording_camera.initialize()

        self.gif_flag = True
        

        # transport garment
        self.garment_transportation()

        cprint("garment transportation finish!", "green")

        for garment in self.garments.garment_group:
            garment.particle_material.set_friction(1.0)
            garment.particle_material.set_damping(10.0)
            garment.particle_material.set_lift(0.0)

        # delete helper
        delete_prim(f"/World/transport_helper/transport_helper_1")
        delete_prim(f"/World/transport_helper/transport_helper_2")
        delete_prim(f"/World/transport_helper/transport_helper_3")
        delete_prim(f"/World/transport_helper/transport_helper_4")

        # set franka to initial position
        self.franka.return_to_initial_position(self.config.initial_position)

        self.create_attach_block()

        cprint("world ready!", "green", on_color="on_green")


    def garment_transportation(self):
        """
        Let the clothes float into the washing machine
        by changing the direction of gravity.
        """
        # change gravity direction
        self.scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1))
        self.scene.CreateGravityMagnitudeAttr().Set(15)
        for i in range(100):
            if not simulation_app.is_running():
                simulation_app.close()
            simulation_app.update()

    def create_attach_block(self, init_position=np.array([0.0, 0.0, 1.0]), scale=None):
        """
        Create attachment block and update the collision group at the same time.
        """
        # create attach block and finish attach
        self.attach = AttachmentBlock(
            self.world,
            self.stage,
            "/World/AttachmentBlock",
            self.garments.garment_mesh_path,
        )
        self.attach.create_block(
            block_name="attach",
            block_position=init_position,
            block_visible=False,
            scale=scale,
        )
        # update attach collision group
        self.collision.update_after_attach()
        for i in range(100):
            self.world.step(render=True)

        cprint("attach block create successfully", "green")

    def set_attach_to_garment(self, attach_position):
        """
        push attach_block to new grasp point and attach to the garment
        """
        # set the position of block
        self.attach.set_block_position(attach_position)
        # create attach
        self.attach.attach()
        # render the world
        self.world.step(render=True)

        cprint("attach block set successfully", "green")

    def get_current_garment_category(self):
        """
        获取当前要抓取的衣物类别
        通过检查场景中剩余的衣物来确定下一个要抓的衣物
        """
        # 获取所有衣物的类别
        all_categories = self.garments.get_garment_categories()
        
        # 找出还未被抓取的衣物
        picked_indices = [item[0] for item in self.picked_garments]
        
        for i, category in enumerate(all_categories):
            if i not in picked_indices:
                print(f"当前要抓取的衣物: 索引 {i}, 类别 {category}")
                return i, category
        
        return None, None
    
    def decide_target_basket(self, category):
        """
        根据衣物类别决定放入哪个篮子
        
        Args:
            category: 衣物类别（字符串）
            
        Returns:
            basket_id: 篮子编号 (1 或 2)
        """
        print(f"\n决策放置位置 - 当前类别: {category}")
        print(f"篮子1当前类别: {self.basket_categories[1]}")
        print(f"篮子2当前类别: {self.basket_categories[2]}")
        
        # 情况1: 篮子1有相同类别
        if self.basket_categories[1] == category:
            print(f"→ 决策: 放入篮子1 (匹配类别 {category})")
            return 1
        
        # 情况2: 篮子2有相同类别
        if self.basket_categories[2] == category:
            print(f"→ 决策: 放入篮子2 (匹配类别 {category})")
            return 2
        
        # 情况3: 都没有匹配，需要分配新类别
        # 如果篮子1为空，优先使用篮子1
        if self.basket_categories[1] is None:
            print(f"→ 决策: 放入篮子1 (篮子1为空，分配新类别 {category})")
            self.basket_categories[1] = category
            return 1
        
        # 如果篮子2为空，使用篮子2
        if self.basket_categories[2] is None:
            print(f"→ 决策: 放入篮子2 (篮子2为空，分配新类别 {category})")
            self.basket_categories[2] = category
            return 2
        
        # 情况4: 两个篮子都有类别且都不匹配
        # 根据已抓取件数决定：奇数件→篮子1，偶数件→篮子2
        num_picked = len(self.picked_garments)
        basket_id = 1 if num_picked % 2 == 0 else 2
        print(f"→ 决策: 放入篮子{basket_id} (两篮子都有类别，按序号分配)")
        print(f"   警告: 篮子{basket_id}中将混合类别 {self.basket_categories[basket_id]} 和 {category}")
        return basket_id
    
    def fetch_and_place_garment(self):
        """
        完整的抓取和放置流程（单件衣物）
        
        Returns:
            bool or str: 成功返回True，失败返回False，语义失败返回 "SEMANTIC_FAILURE"
        """
        # 1. 获取当前要抓取的衣物类别
        garment_index, category = self.get_current_garment_category()
        
        if category is None:
            print("所有衣物已抓取完毕！")
            return False
        
        print(f"\n{'='*60}")
        print(f"开始抓取第 {len(self.picked_garments) + 1} 件衣物")
        print(f"衣物索引: {garment_index}, 类别: {category}")
        print(f"{'='*60}\n")
        
        # 2. 获取抓取点（修改：检查语义分割失败）
        try:
            pick_point = self.point_cloud_camera.get_grasp_point(
                save_visualization_path="Data/GraspALL/Sofa/Affordance/"
            )
            
            # 检查是否返回 None（语义分割失败）
            if pick_point is None:
                print("\n" + "="*70)
                print("语义分割失败：无法识别衣物类别")
                print("可能原因：")
                print("  1. 语义标签设置不正确")
                print("  2. 衣物对象路径错误")
                print("  3. Replicator annotator 未正确初始化")
                print("="*70 + "\n")
                return "SEMANTIC_FAILURE"
                
        except Exception as e:
            print(f"获取抓取点时发生错误: {e}")
            return False
        
        print(f"获取抓取点: {pick_point}")
        
        # 3. 设置attach到衣物
        self.set_attach_to_garment(attach_position=pick_point)
        print("attach设置完成")
        
        # 4. 决定目标篮子
        basket_id = self.decide_target_basket(category)
        target_position = self.basket_positions[basket_id]
        
        # 5. 构建目标位置序列
        target_positions = [
            self.initial_grasp_point,  # 先到初始点
            target_position             # 再到目标篮子
        ]
        
        print(f"\n开始移动衣物到篮子{basket_id}: {target_position}")
        
        # 6. 执行抓取和放置
        if basket_id == 1:
            fetch_result = self.franka.fetch_garment_from_sofa(
                target_positions,
                [0.0, 90.0, 0.0],
                self.attach,
                error_record_file="Data/GraspALL/Sofa/Result/fetch_result.txt",
            )
        else:
            fetch_result = self.franka.fetch_garment_from_sofa(
                target_positions,
                [-180.0, 90.0, 0.0],
                self.attach,
                error_record_file="Data/GraspALL/Sofa/Result/fetch_result.txt",
            )
            
        
        # 7. 记录抓取结果
        if fetch_result:
            self.picked_garments.append((garment_index, category))
            print(f"✓ 成功将衣物 {garment_index} ({category}) 放入篮子{basket_id}")
        else:
            print(f"✗ 抓取衣物 {garment_index} ({category}) 失败")
        
        # 8. 释放attach并返回初始位置
        self.attach.detach()
        self.franka.return_to_initial_position(self.config.initial_position)
        
        print(f"\n当前已抓取: {len(self.picked_garments)} 件衣物")
        print(f"篮子1类别: {self.basket_categories[1]}")
        print(f"篮子2类别: {self.basket_categories[2]}\n")
        
        return fetch_result
    
    def pick_whole_procedure(self):
        """
        完整的抓取流程（所有衣物）
        """
        print("=" * 70)
        print("开始衣物分类抓取任务")
        print("=" * 70)
        
        print("\n当前场景中的衣物类别：")
        for i, category in enumerate(self.garments.get_garment_categories()):
            print(f"  Garment {i}: {category}")
        
        # 循环抓取所有衣物
        success_count = 0
        grasp_attempt = 1
        
        if self.gif_flag:
            gif_generation_thread = threading.Thread(
                target=self.recording_camera.get_rgb_graph
            )
            gif_generation_thread.start()
        
        # 修改：添加语义失败检测
        while True:
            # 检查场景中是否还有衣物
            if not self.point_cloud_camera.has_garments_in_scene():
                print("\n场景中已无衣物，任务完成！")
                break
            
            print(f"\n{'#'*70}")
            print(f"#  抓取尝试第 {grasp_attempt} 次（当前场景仍有衣物）")
            print(f"{'#'*70}\n")
            
            result = self.fetch_and_place_garment()
            
            # 修改：检查是否是语义失败
            if result == "SEMANTIC_FAILURE":
                print("\n" + "!"*70)
                print("! 检测到语义分割失败，立即终止任务")
                print("!"*70 + "\n")
                
                # 打印诊断信息
                print("诊断信息：")
                print(f"  - 已成功抓取: {success_count} 件")
                print(f"  - 总尝试次数: {grasp_attempt} 次")
                print(f"  - 初始衣物数: {self.config.garment_num} 件")
                
                # 清理并退出
                if self.gif_flag:
                    self.recording_camera.create_gif(
                        save_path=get_unique_filename("Data/GraspALL/Sofa/Gif/animation", ".gif")
                    )
                
                print("\n正在关闭仿真...")
                simulation_app.close()
                sys.exit(1)  # 以错误码退出
            
            if result:
                success_count += 1
            
            grasp_attempt += 1
            
            # 防无限循环保护
            max_attempt_limit = self.config.garment_num * 3
            if grasp_attempt > max_attempt_limit:
                print(f"\n警告：已尝试抓取 {grasp_attempt-1} 次，超过最大尝试限制 {max_attempt_limit}")
                print("强制结束抓取任务")
                break
        
        if self.gif_flag:
            self.recording_camera.create_gif(
                save_path=get_unique_filename("Data/GraspALL/Sofa/Gif/animation", ".gif")
            )
        
        # 打印最终统计
        print("\n" + "=" * 70)
        print("任务完成统计")
        print("=" * 70)
        print(f"总计成功抓取: {success_count} 件")
        print(f"总尝试抓取次数: {grasp_attempt-1} 次")
        print(f"初始配置衣物数: {self.config.garment_num} 件")
        print(f"篮子1类别: {self.basket_categories[1]}")
        print(f"篮子2类别: {self.basket_categories[2]}")
        print("\n详细记录:")
        for idx, (garment_idx, cat) in enumerate(self.picked_garments, 1):
            print(f"  第{idx}件: 衣物索引{garment_idx}, 类别{cat}")
        print("=" * 70)
        
        simulation_app.close()



if __name__ == "__main__":

    env = BaseEnv()

    env.pick_whole_procedure()


# ---------------------coding ending---------------------#

# Close the Simulation App
simulation_app.close()
### HWS注释1结束