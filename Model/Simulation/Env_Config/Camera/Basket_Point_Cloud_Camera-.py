"""
Use Point_Cloud_Camera to generate pointcloud graph

pointcloud graph will be used to get which point to catch
"""

import sys

sys.path.append("Env_Config/")
import numpy as np
import torch
from termcolor import cprint
import imageio
from Model.pointnet2_Retrieve_Model import Retrieve_Model as Aff_Model
from Model.pointnet2_Place_Model import Place_Model
from Model.pointnet2_Pick_Model import Pick_Model
from omni.isaac.sensor import Camera

from omni.isaac.core.utils.rotations import euler_angles_to_quat
from Utils_Project.utils import (
    get_unique_filename,
    record_success_failure,
    write_ply,
    furthest_point_sampling,
    write_ply_with_colors,
    write_rgb_image,
    write_depth_image,
)
import omni.replicator.core as rep
import random

from PIL import Image

class Point_Cloud_Camera:
    def __init__(
        self,
        camera_position,
        camera_orientation,
        frequency=20,
        resolution=(512, 512),
        prim_path="/World/point_cloud_camera",
        garment_num: int = 1,
        retrieve_model_path=None,
        place_model_path=None,
        pick_model_path=None,
    ):
        # define camera parameters
        self.camera_position = camera_position
        self.camera_orientation = camera_orientation
        self.frequency = frequency
        self.resolution = resolution
        self.camera_prim_path = prim_path
        self.camera = Camera(
            prim_path=self.camera_prim_path,
            position=self.camera_position,
            orientation=self.camera_orientation,
            frequency=self.frequency,
            resolution=self.resolution,
            )
        self.camera.set_world_pose(
            self.camera_position,
            self.camera_orientation,
            camera_axes="usd"
            )
        # self.initialize(garment_num)
        self.retrieve_model_path = retrieve_model_path
        self.place_model_path = place_model_path
        self.pick_model_path = pick_model_path
        
        # 新增：保存衣物对象引用，用于获取类别信息
        self.garment_wrapper = None

    def set_garment_wrapper(self, garment_wrapper):
        """设置衣物包装对象，用于获取类别信息"""
        self.garment_wrapper = garment_wrapper

    def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
        """
        add semantic objects to camera and add corresponding attribute to camera
        In this way, camera will generate cloud_point of semantic objects.
        """
        self.camera.set_focal_length(4.25)
        print("self.garment_wrapper", self.garment_wrapper)
        # define semantic objects - 为每个衣物设置语义标签，包含类别信息
        for i in range(garment_num):
            semantic_type = "class"
            # 如果有衣物对象，使用其类别信息作为标签
            if self.garment_wrapper:
                category = self.garment_wrapper.get_garment_category_by_index(i)
                semantic_label = f"{category}"
                print(f"设置衣物 {i} 的语义标签: {semantic_label}, 类别: {category}")
            else:
                semantic_label = f"garment_{i}"
                print(f"设置衣物 {i} 的语义标签: {semantic_label}")
            
            prim_path = f"/World/Garment/garment_{i}"
            rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
        
        # add corresponding attribute to camera
        self.camera.initialize()
        
        # 注意：这里不再需要额外的segment_prim_path_list处理，
        # 因为我们已经在上面的循环中处理了所有衣物的语义标签
         # get pointcloud annotator and attach it to camera
        self.render_product = rep.create.render_product(self.camera_prim_path, [512, 512])
        self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
        self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}) 
        # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation")
        self.annotator_bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_3d")
        self.camera.add_distance_to_image_plane_to_frame()
        self.annotator.attach(self.render_product)
        self.annotator_semantic.attach(self.render_product)
        self.annotator_bbox.attach(self.render_product)

    def get_category_color_mapping(self):
        """定义不同衣物类别对应的颜色"""
        category_colors = {
            "Glove": [255, 0, 0],       # 红色 - 连衣裙
            "Tops": [0, 255, 0],        # 绿色 - 上衣
            "Trousers": [0, 0, 255],    # 蓝色 - 裤子
            "Hat": [255, 255, 0],     # 黄色 - 裙子
            "Scarf": [255, 0, 255], # 紫色 - 围巾/领带
            "Tie": [0, 255, 255], # 青色 - 连体衣
            "Hat": [255, 128, 0],       # 橙色 - 帽子
            "Socks": [128, 0, 255],     # 紫蓝色 - 袜子
            "UnderPants": [128, 128, 128], # 灰色 - 内衣
            "Unknown": [0, 0, 0],       # 黑色 - 未知类别
        }
        return category_colors

    def convert_semantic_ids_to_rgb(self, semantic_ids, info):
        """将32位语义ID转换为可视化的RGB图像，根据衣物类别着色"""
        import numpy as np
        
        h, w = semantic_ids.shape
        rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 获取唯一ID
        unique_ids = np.unique(semantic_ids)
        print(f"场景中发现 {len(unique_ids)} 个不同的语义ID")
        
        # 获取类别颜色映射
        category_colors = self.get_category_color_mapping()
        
        # 为每个唯一ID分配颜色
        for semantic_id in unique_ids:
            print("semantic_id", semantic_id)
            # 创建掩码
            mask = (semantic_ids == semantic_id)
            pixel_count = np.sum(mask)
            
            # 确定颜色
            if semantic_id == 0:  # 背景
                color = [0, 0, 0]
                print(f"语义ID {semantic_id} -> 背景 -> 颜色 {color} (像素数: {pixel_count})")
            else:
                # 根据semantic_id直接获取对应的garment_index
                # semantic_id通常从1开始，对应garment_index从0开始
                garment_index = semantic_id - 1
                
                if (self.garment_wrapper and 
                    0 <= garment_index < len(self.garment_wrapper.garment_categories)):
                    category = self.garment_wrapper.garment_categories[garment_index]
                    color = category_colors.get(category, category_colors["Unknown"])
                    print(f"语义ID {semantic_id} -> 衣物索引 {garment_index} -> 类别 {category} -> 颜色 {color} (像素数: {pixel_count})")
                else:
                    # 如果没有类别信息或索引超出范围，使用默认颜色
                    default_colors = [
                        [255, 0, 0], [0, 255, 0], [0, 0, 255], 
                        [255, 255, 0], [255, 0, 255], [0, 255, 255],
                        [128, 128, 128], [255, 128, 0]
                    ]
                    color_idx = garment_index % len(default_colors) if garment_index >= 0 else 0
                    color = default_colors[color_idx]
                    print(f"语义ID {semantic_id} -> 未知类别 -> 颜色 {color} (像素数: {pixel_count})")
            
            rgb_image[mask] = color
        
        return rgb_image

    def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        # # 渲染一帧
        # rep.orchestrator.step()
        
        import json
        # 获取语义数据
        semantic_data = self.annotator_semantic.get_data()
        semantic_ids = semantic_data["data"]
        info = semantic_data.get("info", {})

        # 生成唯一的JSON文件名
        # 以save_path为基础文件名，使用.json扩展名
        json_filename = get_unique_filename(save_path+"Json/json_"+light_intensity, extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            # 处理 numpy/非常规类型，避免 "Object of type ndarray is not JSON serializable"
            def _json_default(o):
                try:
                    import numpy as np
                    if isinstance(o, (np.integer, np.floating, np.bool_)):
                        return o.item()
                    if isinstance(o, np.ndarray):
                        return o.tolist()
                except Exception:
                    pass
                # 尝试将其他非常规类型转换为字符串，保证不报错
                return str(o)

            json.dump(info, f, ensure_ascii=False, indent=4, default=_json_default)
        print(f"成功保存Json文件到: {json_filename}")



        file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
        rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # write_rgb_image(rgb_image, file_name)
        image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"2", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"3", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"4", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"5", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"6", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"7", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"8", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"9", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"10", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"11", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"12", ".png")
        # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        # # write_rgb_image(rgb_image, file_name)
        # image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")



        # # time.sleep(1.5)
        # # print("5秒已过去")

        # file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
        # rgb_data = self.camera.get_rgb()
        # write_rgb_image(rgb_data, file_name)
        # print(f"成功保存RGB图像到: {file_name}")

        # # time.sleep(1.5)
        # # print("5秒已过去")   
        # file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
        # depth_data = self.camera.get_depth()
        # imageio.imwrite(file_name, depth_data)
        # print(f"成功保存深度图像到: {file_name}")
    
    def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
        rgb_data = self.camera.get_rgb()
        # write_rgb_image(rgb_data, file_name)
        image = Image.fromarray(rgb_data)
        image.save(file_name)
        print(f"成功保存RGB图像到: {file_name}")

    
    def get_depth_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
        depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"2", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"3", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"4", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"5", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"6", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"7", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"8", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"9", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"10", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"11", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"12", ".png")
        # depth_data = self.camera.get_depth()
        # image = Image.fromarray(depth_data)
        # image.save(file_name)
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")