import torch
import numpy as np
import random

from isaacsim.core.utils.rotations import euler_angles_to_quat
from omni.physx.scripts import physicsUtils, particleUtils
from pxr import Gf, UsdGeom, Sdf, UsdPhysics, PhysxSchema, UsdLux, UsdShade
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import (
    SingleXFormPrim as XFormPrim,
    SingleClothPrim as ClothPrim,
    SingleParticleSystem as ParticleSystem,
)
from isaacsim.core.api.materials import ParticleMaterial

class WrapGarment:
    def __init__(
        self,
        stage,
        scene,
        garment_num,
        garment_usd_path_dict,
        garment_position,
        garment_orientation,
        garment_scale,
    ) -> None:
        self.stage = stage
        self.scene = scene
        self.garment_mesh_path = []
        self.garment_num = garment_num
        self.garment_group = []
        self.garment_categories = []  # 新增：保存衣物类别信息
        import os
        target = os.getenv("GRASPALL_TARGET")
        available = range(130)
        trial_asset = os.getenv("GRASPALL_SOCK_TEST_USD")
        if trial_asset:
            if not os.path.isabs(trial_asset) or not os.path.isfile(trial_asset):
                raise ValueError("GRASPALL_SOCK_TEST_USD must be an existing absolute USD path")
            asset_id = {"Socks8.usd": 52, "Socks9.usd": 53}[os.path.basename(trial_asset)]
            garment_usd_path_dict = {**garment_usd_path_dict, f"cloth{asset_id}": trial_asset}
            random_numbers = [asset_id] + random.sample(
                [i for i in available if i not in (52, 53)], garment_num - 1
            )
        elif target:
            pool = [i for i in available if garment_usd_path_dict[f"cloth{i}"].split("/")[-2] == target]
            first = random.choice(pool)
            others = [i for i in available if i not in pool]
            random_numbers = [first] + random.sample(others, garment_num - 1)
            random.shuffle(random_numbers)
        else:
            random_numbers = random.sample(available, garment_num)

        for i in range(garment_num):
            # define key to get specific garment_usd_path
            key = f"cloth{random_numbers[i]}"
            print(key)
            if i == 147:
                garment = Garment(
                    self.stage,
                    self.scene,
                    garment_usd_path_dict[key],
                    garment_position[i],
                    garment_orientation[i],
                    [0.0029, 0.0029, 0.0029],
                    garment_index=i,
                )
            else:
                garment = Garment(
                    self.stage,
                    self.scene,
                    garment_usd_path_dict[key],
                    garment_position[i],
                    garment_orientation[i],
                    garment_scale[i],
                    garment_index=i,
                )
            self.garment_mesh_path.append(garment.get_garment_prim_path())
            self.garment_group.append(garment)
            self.garment_categories.append(garment.get_garment_category())  # 保存类别信息

    def get_garment_categories(self):
        """获取所有衣物的类别信息"""
        print("self.garment_categories:", self.garment_categories)
        return self.garment_categories

    def get_garment_category_by_index(self, index):
        """根据索引获取特定衣物的类别"""
        if 0 <= index < len(self.garment_categories):
            return self.garment_categories[index]
        return "Unknown"

    def washmachine_get_cur_poses(self, garment_index):
        cur_pose = []
        for i in range(self.garment_num):
            if garment_index[i] is False:
                pose = [-1.0, -0.55, 0.0]
            else:
                pose = self.garment_group[i].garment_mesh.get_world_pose()[0]
            cur_pose.append(pose)
        return cur_pose

    def get_cur_poses(self):
        cur_pose = []
        for i in range(self.garment_num):
            pose = self.garment_group[i].garment_mesh.get_world_pose()[0]
            cur_pose.append(pose)
        return cur_pose


"""
Class Garment
used to grnerate one piece of garment
It will be encapsulated into Class WrapGarment to generate many garments(gatment_nums can be changed)
you can also use Class Garment seperately
"""


class Garment:
    def __init__(
        self,
        stage,
        scene,
        usd_path,
        position=torch.tensor,
        orientation=[0.0, 0.0, 0.0],
        scale=[1.0, 1.0, 1.0],
        garment_index=int,
    ):
        self.stage = stage
        self.scene = scene
        self.usd_path = usd_path
        self.garment_view = UsdGeom.Xform.Define(self.stage, "/World/Garment")
        self.garment_name = f"garment_{garment_index}"
        self.garment_prim_path = f"/World/Garment/garment_{garment_index}"
        self.garment_mesh_prim_path = self.garment_prim_path + "/mesh/mesh"
        print("self.garment_mesh_prim_path", self.garment_mesh_prim_path)
        self.particle_system_path = "/World/Garment/particleSystem"
        self.particle_material_path = "/World/Garment/particleMaterial"
        self.garment_position = position
        self.garment_orientation = euler_angles_to_quat(orientation, degrees=True)
        self.garment_scale = scale

        # 新增：从路径中提取衣物类别
        self.garment_category = self._extract_category_from_path(usd_path)

        # when define the particle cloth initially
        # we need to define global particle system & material to control the attribute of particle

        # particle system
        self.particle_system = ParticleSystem(
            prim_path=self.particle_system_path,
            simulation_owner=self.scene.GetPath(),
            particle_contact_offset=0.008,
            enable_ccd=True,
            global_self_collision_enabled=True,
            non_particle_collision_enabled=True,
            solver_position_iteration_count=16,
            # ----optional parameter---- #
            # contact_offset=0.01,
            # rest_offset=0.008,
            # solid_rest_offset=0.01,
            # fluid_rest_offset=0.01,
        )

        # particle material
        self.particle_material = ParticleMaterial(
            prim_path=self.particle_material_path,
            friction=0.1*1.5,
            drag=0.0,
            lift=0.1,
            particle_friction_scale=1.0,
            particle_adhesion_scale=1.0,
            damping=0.4*1.5,
        )

        # bind particle material to particle system
        physicsUtils.add_physics_material_to_prim(
            self.stage,
            self.stage.GetPrimAtPath(self.particle_system_path),
            self.particle_material_path,
        )

        # add garment to stage
        add_reference_to_stage(self.usd_path, self.garment_prim_path)

        # garment configuration
        # define Xform garment in stage
        self.garment = XFormPrim(
            prim_path=self.garment_prim_path,
            name=self.garment_name,
            orientation=self.garment_orientation,
            position=self.garment_position,
            scale=self.garment_scale,
        )
        # add particle cloth prim attribute
        print(self.garment_name)
        self.garment_mesh = ClothPrim(
            name=self.garment_name + "_mesh",
            prim_path=self.garment_mesh_prim_path,
            particle_system=self.particle_system,
            particle_material=self.particle_material,
            particle_mass=0.05,
            stretch_stiffness=1e15,
            bend_stiffness=5.0,
            shear_stiffness=5.0,
            spring_damping=10.0,
        )
        # get particle controller
        self.particle_controller = self.garment_mesh._cloth_prim_view

    def _extract_category_from_path(self, usd_path):
        """从USD路径中提取衣物类别"""
        try:
            # 分割路径，查找 /Assets/Garment*/ 后的第一个目录
            for marker in ("/Assets/Garment/", "/Assets/Garment/"):
                path_parts = usd_path.split(marker)
                if len(path_parts) > 1:
                    garment_parts = path_parts[1].split("/")
                    if len(garment_parts) > 0:
                        return garment_parts[0]  # 例如: "Glove", "Top", "Trousers" 等
            return "Unknown"
        except:
            return "Unknown"

    def get_garment_prim_path(self):
        return self.garment_prim_path

    def get_garment_category(self):
        """获取衣物类别"""
        return self.garment_category
