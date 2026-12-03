# Open the Simulation App
import json
import os
import sys
from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PLC2_ROOT = PROJECT_ROOT / "Model_PLC2"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(RELEASE_ROOT))
sys.path.insert(0, str(MODEL_PLC2_ROOT))

from isaacsim import SimulationApp
gpu_index = int(os.getenv("GRASPALL_GPU", "0"))
simulation_app = SimulationApp({
    "headless": os.getenv("GRASPALL_HEADLESS", "False").lower() == "true",
    "active_gpu": gpu_index,
    "physics_gpu": gpu_index,
})

# ---------------------coding begin---------------------#
import numpy as np
import omni.replicator.core as rep
import threading
import time
import random
from termcolor import cprint
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from omni.physx.scripts import physicsUtils
from pxr import Gf, Usd, UsdGeom
from isaacsim.core.utils.prims import delete_prim, set_prim_visibility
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
    get_unique_filename,
    load_basket_transport_helper,
)
# from Env_Config.Utils_Project.Basket_Collision_Group import Collision_Group
from Env_Config.Utils_Project.Bed_Collision_Group import Collision_Group
from Env_Config.Utils_Project.AttachmentBlock import AttachmentBlock
from Env_Config.Camera.Sofa_Point_Cloud_Camera import Point_Cloud_Camera
from Env_Config.Camera.Recording_Camera import Recording_Camera
from graspall.inference import GraspALLOnlineInferencer


CATEGORY_ALIASES = {
    "brief": "underpants",
    "briefs": "underpants",
    "underpant": "underpants",
    "underpants": "underpants",
    "underpanties": "underpants",
    "socks": "sock",
    "sock": "sock",
    "gloves": "glove",
    "glove": "glove",
    "hats": "hat",
    "hat": "hat",
    "scarfs": "scarf",
    "scarves": "scarf",
    "scarf": "scarf",
    "ties": "tie",
    "tie": "tie",
    "tops": "top",
    "top": "top",
    "trouser": "trousers",
    "trousers": "trousers",
}
CLOTHING_CATEGORIES = {"top", "trousers", "underpants", "sock"}
ACCESSORY_CATEGORIES = {"hat", "tie", "scarf", "glove"}
PAIRED_CATEGORIES = {"sock", "glove"}
LIGHT_INTENSITY_LEVELS = {
    1: 12000,
    2: 9000,
    3: 6000,
    4: 5000,
    5: 4000,
    6: 3000,
    7: 2000,
    8: 1500,
    9: 1000,
    10: 700,
    11: 500,
    12: 300,
}


class BaseEnv:
    def __init__(
        self,
        random_flag=True,
        model_path=None,
        rgb_flag=False,
        gif_flag=False,
        save_rgb_grasp_vis=True,
        save_mask_vis=True,
        visualization_dir=None,
        result_dir=None,
        plc2_device=None,
        plc2_top_k=2000,
        plc2_min_mask_area=3000,
        plc2_mask_confidence_threshold=0.95,
        light_level=3,
        bed_static_friction=2.0,
        bed_dynamic_friction=1.5,
        skip_post_grasp_approach=False,
    ):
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
        self.scene.CreateGravityMagnitudeAttr().Set(12)

        # get environment config
        self.config = Config()
        self.light_level = int(light_level)
        self.light_intensity = self.get_light_intensity(self.light_level)
        self.bed_static_friction = float(bed_static_friction)
        self.bed_dynamic_friction = float(bed_dynamic_friction)
        self.skip_post_grasp_approach = bool(skip_post_grasp_approach)

        # set global light
        self.sphere_light = rep.create.light(position=[0.06916, -3.78096, 2.72479], rotation=[90.0, 90.0, 0.0], light_type="sphere", intensity=self.light_intensity)

        # load recording_camera (use this camera to generate gif)
        self.recording_camera = Recording_Camera(
            camera_position=np.array([0.88348, 2.44706, 2.68234]),
            camera_orientation=np.array([-0.40302, -0.23432, 0.44467, 0.76481]),
        )

        self.gif_flag = gif_flag
        
        self.point_cloud_camera = Point_Cloud_Camera(
            camera_position=np.array([3.74512, 1.10294, 3.0434]),
            camera_orientation=np.array([0.0, 0.0, 0.25882, 0.96593]),
            garment_num=self.config.garment_num,
        )

        delete_prim(f"/World/Franka")
        # load franka
        self.franka = WrapFranka(
            self.world,
            self.config.robot_position,
            self.config.robot_orientation,
            prim_path="/World/Franka",
            robot_name="franka_robot",
        )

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

        delete_prim(f"/World/Bed")
        self.bed = Wrap_bed(
            self.config.bed_position,
            self.config.bed_orientation,
            self.config.bed_scale,
            self.config.bed_usd_path,
            self.config.bed_prim_path,
        )
        self.set_bed_physics_material(
            static_friction=self.bed_static_friction,
            dynamic_friction=self.bed_dynamic_friction,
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
        self.apply_light_level(self.light_level)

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
        self.point_cloud_camera.set_garment_wrapper(self.garments)

        self.garment_index = [True] * self.config.garment_num

        for i in range(25):
            self.world.step(
                render=True
            )  # render the world to wait the garment disappear

        load_basket_transport_helper(self.world)

        # # create collision group
        self.collision = Collision_Group(self.stage)

        result_dir = Path(result_dir) if result_dir is not None else PROJECT_ROOT / "Data" / "GraspALL" / "Bed" / "Result"
        result_dir.mkdir(parents=True, exist_ok=True)
        self.event_record_file = result_dir / "bed_eval_events.jsonl"
        self.event_record_file.parent.mkdir(parents=True, exist_ok=True)
        self.fetch_result_file = result_dir / "fetch_result.txt"
        self.visualization_dir = Path(visualization_dir) if visualization_dir is not None else PROJECT_ROOT / "Data" / "GraspALL" / "Bed" / "Affordance"
        self.visualization_dir.mkdir(parents=True, exist_ok=True)
        self.save_rgb_grasp_vis = bool(save_rgb_grasp_vis)
        self.save_mask_vis = bool(save_mask_vis)
        checkpoint_dir = Path(model_path) if model_path else MODEL_PLC2_ROOT / "checkpoints_100epoch"
        self.grasp_inferencer = GraspALLOnlineInferencer(
            checkpoint_dir=checkpoint_dir,
            device=plc2_device,
            top_k=plc2_top_k,
            min_mask_area=plc2_min_mask_area,
            mask_confidence_threshold=plc2_mask_confidence_threshold,
        )

        self.basket_categories = {
            1: "clothing",  # basket 1: top / trousers / underpants / sock
            2: "accessory",  # basket 2: hat / tie / scarf / glove
        }
        self.support_name = "bed"
        self.support_prim_paths = [self.config.bed_prim_path, "/World/Bed"]
        self.support_fallback_center = np.asarray(self.config.bed_position, dtype=float)
        self.support_fallback_half_extent = np.asarray([1.5, 1.0, 0.9], dtype=float)
        self.support_bounds_cache = None
        
        self.picked_garments = []
        self.attempt_records = []
        
        # 定义篮子放置位置
        # self.basket_positions = {
        #     1: [0.58, 1.22, 0.95],   # 篮子1的放置点
        #     2: [-0.70, 1.22, 0.95]   # 篮子2的放置点
        # }

        self.basket_positions = {
            1: [3.24116, 0.75188, 0.85],
            2: [4.26193 , 0.75188, 0.85],
        }
        
        # 定义抓取前的初始点
        self.initial_grasp_point = [3.74512, 0.51011, 0.36857]

        self.world.reset()

        cprint("world load successfully", "green", on_color="on_green")

        # -------------------initialize world------------------- #

        # initialize camera
        self.point_cloud_camera.initialize(self.config.garment_num)

        self.recording_camera.initialize()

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

        # # set franka to initial position
        self.franka.return_to_initial_position(self.config.initial_position)
        cprint("franka initial!", "green")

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

    def normalize_category(self, category):
        if category is None:
            return None
        key = str(category).strip().lower()
        return CATEGORY_ALIASES.get(key, key)

    def category_group(self, category):
        category = self.normalize_category(category)
        if category in CLOTHING_CATEGORIES:
            return "clothing"
        if category in ACCESSORY_CATEGORIES:
            return "accessory"
        return "unknown"

    def _json_default(self, value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return str(value)

    def record_event(self, event_type, **payload):
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event_type,
            **payload,
        }
        with self.event_record_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=self._json_default) + "\n")

    def get_light_intensity(self, light_level):
        light_level = int(light_level)
        if light_level not in LIGHT_INTENSITY_LEVELS:
            raise ValueError(
                f"light_level必须是1-12，当前为 {light_level}。"
                f"可选等级: {LIGHT_INTENSITY_LEVELS}"
            )
        return LIGHT_INTENSITY_LEVELS[light_level]

    def apply_light_level(self, light_level):
        self.light_level = int(light_level)
        self.light_intensity = self.get_light_intensity(self.light_level)
        room_light_prim = self.stage.GetPrimAtPath("/World/Room/Room/SphereLight")
        if room_light_prim and room_light_prim.IsValid():
            room_light_prim.GetAttribute("inputs:intensity").Set(self.light_intensity)
        print(f"设置bed光照等级: {self.light_level}/12, intensity={self.light_intensity}")

    def set_bed_physics_material(self, static_friction=2.0, dynamic_friction=1.5, restitution=0.0):
        bed_prim = self.stage.GetPrimAtPath(self.config.bed_prim_path)
        if not bed_prim or not bed_prim.IsValid():
            raise RuntimeError(f"找不到床prim，无法绑定PhysicsMaterial: {self.config.bed_prim_path}")

        material_path = f"{self.config.bed_prim_path}/PhysicsMaterial"
        self.bed_physics_material = PhysicsMaterial(
            prim_path=material_path,
            name="BedPhysicsMaterial",
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=restitution,
        )
        physicsUtils.add_physics_material_to_prim(
            self.stage,
            bed_prim,
            material_path,
        )
        print(
            "设置床PhysicsMaterial: "
            f"static_friction={static_friction}, "
            f"dynamic_friction={dynamic_friction}, "
            f"restitution={restitution}"
        )

    def _semantic_label_from_id(self, semantic_id, info):
        id_to_labels = info.get("idToLabels", {}) if isinstance(info, dict) else {}
        semantic_id = int(semantic_id)
        r = semantic_id & 0xFF
        g = (semantic_id >> 8) & 0xFF
        b = (semantic_id >> 16) & 0xFF
        a = (semantic_id >> 24) & 0xFF
        candidates = [
            semantic_id,
            str(semantic_id),
            f"({r}, {g}, {b}, {a})",
            f"({r},{g},{b},{a})",
        ]
        for key in candidates:
            if key in id_to_labels:
                label = id_to_labels[key]
                if isinstance(label, dict):
                    return label.get("class")
        return None

    def get_actual_category_at_point(self, point_xy, image_shape, radius=5):
        semantic_ids, info = self.point_cloud_camera.get_semantic_data()
        semantic_ids = np.asarray(semantic_ids)
        if semantic_ids.ndim != 2:
            return None

        x, y = point_xy
        img_h, img_w = image_shape[:2]
        sem_h, sem_w = semantic_ids.shape[:2]
        x = int(np.clip(round((x + 0.5) * sem_w / img_w - 0.5), 0, sem_w - 1))
        y = int(np.clip(round((y + 0.5) * sem_h / img_h - 0.5), 0, sem_h - 1))

        labels = []
        y0, y1 = max(0, y - radius), min(sem_h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(sem_w, x + radius + 1)
        for semantic_id in semantic_ids[y0:y1, x0:x1].reshape(-1):
            label = self.normalize_category(self._semantic_label_from_id(semantic_id, info))
            if label not in (None, "background", "unlabelled", "unlabeled"):
                labels.append(label)
        if not labels:
            return None
        return max(set(labels), key=labels.count)

    def _to_numpy_position(self, value):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value, dtype=float).reshape(-1)[:3]

    def get_garment_world_position(self, garment):
        try:
            prim = self.stage.GetPrimAtPath(garment.garment_mesh_prim_path)
            if prim and prim.IsValid():
                bbox_cache = UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(),
                    [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
                )
                bbox_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
                bounds_min = self._to_numpy_position(bbox_range.GetMin())
                bounds_max = self._to_numpy_position(bbox_range.GetMax())
                if np.all(np.isfinite(bounds_min)) and np.all(np.isfinite(bounds_max)) and np.all(bounds_max > bounds_min):
                    return (bounds_min + bounds_max) / 2.0
        except Exception as e:
            print(f"获取衣物包围盒中心失败，回退到world pose: {e}")

        try:
            position = garment.garment_mesh.get_world_pose()[0]
        except Exception:
            position = garment.garment.get_world_pose()[0]
        return self._to_numpy_position(position)

    def get_support_bounds(self):
        if self.support_bounds_cache is not None:
            return self.support_bounds_cache

        for prim_path in self.support_prim_paths:
            prim = self.stage.GetPrimAtPath(prim_path)
            if not prim or not prim.IsValid():
                continue
            try:
                bbox_cache = UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(),
                    [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
                )
                bbox_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
                bounds_min = self._to_numpy_position(bbox_range.GetMin())
                bounds_max = self._to_numpy_position(bbox_range.GetMax())
                if np.all(np.isfinite(bounds_min)) and np.all(np.isfinite(bounds_max)) and np.all(bounds_max > bounds_min):
                    self.support_bounds_cache = (bounds_min, bounds_max, prim_path)
                    return self.support_bounds_cache
            except Exception as e:
                print(f"获取{self.support_name}包围盒失败 {prim_path}: {e}")

        bounds_min = self.support_fallback_center - self.support_fallback_half_extent
        bounds_max = self.support_fallback_center + self.support_fallback_half_extent
        self.support_bounds_cache = (bounds_min, bounds_max, "fallback")
        return self.support_bounds_cache

    def get_garments_on_support(self, xy_margin=0.15, z_below_margin=0.2, z_above_margin=0.35):
        bounds_min, bounds_max, bounds_source = self.get_support_bounds()
        lower = bounds_min.copy()
        upper = bounds_max.copy()
        lower[:2] -= xy_margin
        upper[:2] += xy_margin
        lower[2] -= z_below_margin
        upper[2] += z_above_margin

        categories = self.garments.get_garment_categories()
        garments_on_support = []
        for index, garment in enumerate(self.garments.garment_group):
            try:
                position = self.get_garment_world_position(garment)
            except Exception as e:
                print(f"无法获取衣物 {index} 位置，跳过床/沙发区域统计: {e}")
                continue

            in_region = bool(np.all(position >= lower) and np.all(position <= upper))
            if in_region:
                category = categories[index] if index < len(categories) else "Unknown"
                garments_on_support.append({
                    "index": index,
                    "category": category,
                    "position": position,
                })

        print(
            f"当前仍在{self.support_name}区域内的衣物: {len(garments_on_support)} 件 "
            f"(bounds={bounds_source})"
        )
        for item in garments_on_support:
            print(
                f"  Garment {item['index']}: {item['category']}, "
                f"position={np.round(item['position'], 4).tolist()}"
            )
        return garments_on_support

    def has_garments_on_support(self):
        return len(self.get_garments_on_support()) > 0

    def decide_target_basket(self, category):
        category = self.normalize_category(category)
        group = self.category_group(category)
        if group == "clothing":
            print(f"→ 决策: {category} 属于衣物类，放入框子1")
            return 1
        if group == "accessory":
            print(f"→ 决策: {category} 属于配饰类，放入框子2")
            return 2
        raise ValueError(f"未知衣物类别，无法决定篮子: {category}")

    def capture_rgbd_for_plc2(self):
        hidden_prims = ["/World/Franka", "/World/AttachmentBlock"]
        original_visibility = {}
        try:
            for prim_path in hidden_prims:
                prim = self.stage.GetPrimAtPath(prim_path)
                if prim and prim.IsValid():
                    original_visibility[prim_path] = (
                        prim,
                        UsdGeom.Imageable(prim).GetVisibilityAttr().Get(),
                    )
                    set_prim_visibility(prim, False)
            for _ in range(2):
                self.world.step(render=True)

            rgb_data = self.point_cloud_camera.get_rgb_data()
            depth_data = self.point_cloud_camera.get_depth_data()
            return rgb_data, depth_data
        finally:
            for prim, visibility in original_visibility.values():
                set_prim_visibility(prim, visibility != UsdGeom.Tokens.invisible)
            for _ in range(2):
                self.world.step(render=True)
    
    def fetch_and_place_garment(self, attempt):
        """
        完整的抓取和放置流程（单件衣物）
        
        Returns:
            bool or str: 成功返回True，失败返回False，语义失败返回 "SEMANTIC_FAILURE"
        """
        print(f"\n{'='*60}")
        print(f"开始抓取第 {attempt} 件衣物")
        print(f"{'='*60}\n")

        try:
            rgb_data, depth_data = self.capture_rgbd_for_plc2()
            inference = self.grasp_inferencer.predict(
                rgb_data,
                depth_data,
                save_visualization_path=self.visualization_dir,
                save_rgb_grasp=self.save_rgb_grasp_vis,
                save_mask=self.save_mask_vis,
            )
            if inference is None:
                self.record_event("semantic_failure", attempt=attempt, reason="model_returned_no_grasp")
                return "SEMANTIC_FAILURE"
        except Exception as e:
            self.record_event("grasp_inference_error", attempt=attempt, error=str(e))
            print(f"PLC2模型推理抓取点时发生错误: {e}")
            return False

        predicted_category = self.normalize_category(inference["class_name"])
        actual_category = self.get_actual_category_at_point(inference["point_xy"], np.asarray(rgb_data).shape)
        predicted_group = self.category_group(predicted_category)
        actual_group = self.category_group(actual_category)
        class_match = actual_category is not None and predicted_category == actual_category
        group_match = actual_category is not None and predicted_group == actual_group

        if actual_category is None:
            self.record_event(
                "ground_truth_unavailable",
                attempt=attempt,
                predicted_category=predicted_category,
                point_xy=inference["point_xy"],
            )
        elif not class_match:
            self.record_event(
                "classification_mismatch",
                attempt=attempt,
                predicted_category=predicted_category,
                actual_category=actual_category,
                predicted_group=predicted_group,
                actual_group=actual_group,
                point_xy=inference["point_xy"],
                depth=inference["depth"],
                mask_area=inference["mask_area"],
                rgb_grasp_visualization=inference.get("rgb_grasp_visualization"),
                mask_visualization=inference.get("mask_visualization"),
            )

        if actual_category is not None and not group_match:
            self.record_event(
                "wrong_basket",
                attempt=attempt,
                predicted_category=predicted_category,
                actual_category=actual_category,
                predicted_group=predicted_group,
                actual_group=actual_group,
                predicted_basket=self.decide_target_basket(predicted_category),
                expected_basket=self.decide_target_basket(actual_category),
            )

        try:
            grasp_point_3d = self.point_cloud_camera.convert_2d_to_3d(
                inference.get("depth_point_xy", inference["point_xy"]),
                inference["depth"],
            )
            pick_point = self.point_cloud_camera.find_nearest_point_in_pointcloud(grasp_point_3d).reshape(1, 3)
        except Exception as e:
            self.record_event(
                "grasp_point_projection_error",
                attempt=attempt,
                predicted_category=predicted_category,
                actual_category=actual_category,
                point_xy=inference["point_xy"],
                depth=inference["depth"],
                error=str(e),
            )
            print(f"抓取点从2D转换到3D失败: {e}")
            return False

        print(f"PLC2预测类别: {predicted_category}, 真实类别: {actual_category}")
        print(f"获取抓取点: {pick_point}")

        self.set_attach_to_garment(attach_position=pick_point)
        print("attach设置完成")

        basket_id = self.decide_target_basket(predicted_category)
        target_position = self.basket_positions[basket_id]
        target_positions = [
            self.initial_grasp_point,
            target_position,
        ]

        print(f"\n开始移动衣物到篮子{basket_id}: {target_position}")

        target_orientation = [-90, 90, 90] if basket_id == 1 else [90, -90, 90]
        if self.skip_post_grasp_approach:
            fetch_result = self.franka.fetch_garment_direct_to_target(
                self.initial_grasp_point,
                target_position,
                target_orientation,
                self.attach,
                error_record_file=str(self.fetch_result_file),
            )
        else:
            fetch_result = self.franka.fetch_garment_from_sofa(
                target_positions,
                target_orientation,
                self.attach,
                error_record_file=str(self.fetch_result_file),
            )

        event_payload = {
            "attempt": attempt,
            "predicted_category": predicted_category,
            "actual_category": actual_category,
            "predicted_group": predicted_group,
            "actual_group": actual_group,
            "class_match": class_match,
            "group_match": group_match,
            "basket_id": basket_id,
            "point_xy": inference["point_xy"],
            "pick_point": pick_point,
            "skip_post_grasp_approach": self.skip_post_grasp_approach,
            "rgb_grasp_visualization": inference.get("rgb_grasp_visualization"),
            "mask_visualization": inference.get("mask_visualization"),
        }
        self.attempt_records.append(event_payload)
        if fetch_result:
            self.picked_garments.append(event_payload)
            self.record_event("pick_place_result", success=class_match, physical_success=True, **event_payload)
            print(f"✓ 已将PLC2预测为 {predicted_category} 的衣物放入篮子{basket_id}")
        else:
            self.record_event("pick_place_result", success=False, physical_success=False, **event_payload)
            print(f"✗ 抓取/放置 PLC2预测为 {predicted_category} 的衣物失败")

        self.attach.detach()
        self.franka.return_to_initial_position(self.config.initial_position)

        print(f"\n当前已抓取: {len(self.picked_garments)} 件衣物")
        print(f"篮子1类别: {self.basket_categories[1]}")
        print(f"篮子2类别: {self.basket_categories[2]}\n")

        return bool(fetch_result and class_match)
    
    def pick_whole_procedure(self):
        """
        完整的抓取流程（所有衣物）
        """
        print("=" * 70)
        print("开始衣物分类抓取任务")
        print("=" * 70)
        
        # for i in range(5000):
        #         self.world.step(
        #             render=True
        #         )

        garment_categories = self.garments.get_garment_categories()
        print("\n当前场景中的衣物类别：")
        for i, category in enumerate(garment_categories):
            print(f"  Garment {i}: {category}")
        
        generated_garment_num = int(self.config.garment_num)
        initial_support_garments = self.get_garments_on_support()
        initial_garment_num = len(initial_support_garments)
        support_garment_categories = [item["category"] for item in initial_support_garments]
        paired_garment_count = sum(
            1 for category in support_garment_categories
            if self.normalize_category(category) in PAIRED_CATEGORIES
        )
        max_grasp_attempts = initial_garment_num + paired_garment_count
        physical_success_count = 0
        semantic_success_count = 0
        attempts_done = 0
        print(
            f"\n抓取次数预算: 生成衣物 {generated_garment_num} 件，"
            f"初始仍在{self.support_name}区域 {initial_garment_num} 件 + "
            f"成对类别额外 {paired_garment_count} 次 = {max_grasp_attempts} 次"
        )
        
        if self.gif_flag:
            gif_generation_thread = threading.Thread(
                target=self.recording_camera.get_rgb_graph
            )
            gif_generation_thread.start()
        
        # Socks and gloves are paired objects, so each such category gets one extra grasp.
        for grasp_attempt in range(1, max_grasp_attempts + 1):
            remaining_support_garments = self.get_garments_on_support()
            if not remaining_support_garments:
                print(f"\n{self.support_name}区域中已无衣物，提前完成任务！")
                break
            
            print(f"\n{'#'*70}")
            print(f"#  抓取尝试第 {grasp_attempt}/{max_grasp_attempts} 次（当前{self.support_name}区域仍有衣物）")
            print(f"{'#'*70}\n")
            
            attempts_done = grasp_attempt
            result = self.fetch_and_place_garment(grasp_attempt)
            
            # 修改：检查是否是语义失败
            if result == "SEMANTIC_FAILURE":
                print("\n" + "!"*70)
                print("! 检测到语义分割失败，立即终止任务")
                print("!"*70 + "\n")
                
                # 打印诊断信息
                print("诊断信息：")
                print(f"  - 物理抓取成功: {physical_success_count} 件")
                print(f"  - 分类正确成功: {semantic_success_count} 件")
                print(f"  - 总尝试次数: {attempts_done} 次")
                print(f"  - 生成衣物数: {generated_garment_num} 件")
                print(f"  - 初始仍在{self.support_name}区域衣物数: {initial_garment_num} 件")
                print(f"  - 成对类别额外次数: {paired_garment_count} 次")
                
                # 清理并退出
                if self.gif_flag:
                    self.recording_camera.create_gif(
                        save_path=get_unique_filename("Data/GraspALL/Bed/Gif/animation", ".gif")
                    )
                
                print("\n正在关闭仿真...")
                simulation_app.close()
                sys.exit(1)  # 以错误码退出
            
            physical_success_count = len(self.picked_garments)
            semantic_success_count = sum(
                1 for item in self.picked_garments if item.get("class_match")
            )
        
        final_support_garments = self.get_garments_on_support()
        has_remaining_garments = len(final_support_garments) > 0
        task_success = not has_remaining_garments
        self.record_event(
            "task_result",
            success=task_success,
            light_level=self.light_level,
            light_intensity=self.light_intensity,
            bed_static_friction=self.bed_static_friction,
            bed_dynamic_friction=self.bed_dynamic_friction,
            generated_garment_num=generated_garment_num,
            initial_garment_num=initial_garment_num,
            paired_garment_count=paired_garment_count,
            max_grasp_attempts=max_grasp_attempts,
            attempts_done=attempts_done,
            remaining_garments=has_remaining_garments,
            remaining_garment_count=len(final_support_garments),
            physical_success_count=physical_success_count,
            semantic_success_count=semantic_success_count,
        )
        if task_success:
            print(
                f"\n任务成功：生成 {generated_garment_num} 件衣物，"
                f"初始仍在{self.support_name}区域 {initial_garment_num} 件，"
                f"抓取预算 {max_grasp_attempts} 次，执行 {attempts_done} 次后{self.support_name}区域中无衣物。"
            )
        else:
            print(
                f"\n任务失败：生成 {generated_garment_num} 件衣物，"
                f"初始仍在{self.support_name}区域 {initial_garment_num} 件，"
                f"抓取预算 {max_grasp_attempts} 次，已执行 {attempts_done} 次后{self.support_name}区域中仍有衣物。"
            )
        
        if self.gif_flag:
            self.recording_camera.create_gif(
                save_path=get_unique_filename("Data/GraspALL/Bed/Gif/animation", ".gif")
            )
        
        # 打印最终统计
        print("\n" + "=" * 70)
        print("任务完成统计")
        print("=" * 70)
        classification_error_count = sum(
            1 for item in self.picked_garments if not item.get("class_match")
        )
        print(f"物理抓取成功: {physical_success_count} 件")
        print(f"分类正确成功: {semantic_success_count} 件")
        print(f"分类错误记录: {classification_error_count} 件")
        print(f"总尝试抓取次数: {attempts_done} 次")
        print(f"光照等级: {self.light_level}/12, intensity={self.light_intensity}")
        print(f"床摩擦: static={self.bed_static_friction}, dynamic={self.bed_dynamic_friction}")
        print(f"生成衣物数: {generated_garment_num} 件")
        print(f"初始仍在{self.support_name}区域衣物数: {initial_garment_num} 件")
        print(f"成对类别额外抓取次数: {paired_garment_count} 次")
        print(f"最大抓取次数预算: {max_grasp_attempts} 次")
        print(f"{self.support_name}区域是否仍有衣物: {has_remaining_garments}")
        print(f"任务是否成功: {task_success}")
        print(f"篮子1类别: {self.basket_categories[1]}")
        print(f"篮子2类别: {self.basket_categories[2]}")
        print("\n详细记录:")
        for idx, item in enumerate(self.picked_garments, 1):
            print(
                f"  第{idx}件: 预测={item.get('predicted_category')}, "
                f"真实={item.get('actual_category')}, "
                f"篮子={item.get('basket_id')}, "
                f"分类匹配={item.get('class_match')}"
            )
        print("=" * 70)
        
        simulation_app.close()
        return task_success
        

if __name__ == "__main__":


    env = BaseEnv()

    env.pick_whole_procedure()

    if env.gif_flag:
        env.recording_camera.create_gif(
            save_path=get_unique_filename("Data/Basket/Retrieve/gif/animation", ".gif")
        )

    env.world.clear_instance()


# ---------------------coding ending---------------------#

# Close the Simulation App
simulation_app.close()
