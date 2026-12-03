"""
Use Bed_Camera to generate pointcloud graph

pointcloud graph will be used to get which point to catch
"""

import sys

sys.path.append("Env_Config/")

from termcolor import cprint
from omni.isaac.sensor import Camera
from Utils_Project.utils import (
    get_unique_filename,
)
import omni.replicator.core as rep

# 新增
from PIL import Image
import imageio


class Bed_Camera:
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
        self.retrieve_model_path = retrieve_model_path
        self.place_model_path = place_model_path
        self.pick_model_path = pick_model_path
        
        self.garment_wrapper = None
        self.semantic_id_to_garment_index = {}

    def set_garment_wrapper(self, garment_wrapper):
        """设置衣物包装对象，用于获取类别信息"""
        print("garment_wrapper", garment_wrapper)
        self.garment_wrapper = garment_wrapper

    def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
        """
        add semantic objects to camera and add corresponding attribute to camera
        In this way, camera will generate cloud_point of semantic objects.
        """
        self.camera.set_focal_length(4.25)
        for i in range(garment_num):
            semantic_type = "class"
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

    def decode_argb_to_rgba(self, argb_value):
        """
        将32位无符号整数解码为RGBA四元组（小端序）
        
        参数:
            argb_value: 32位无符号整数，编码格式为小端序RGBA
        返回:
            (R, G, B, A)四元组，每个分量范围0-255
        """
        # 确保输入是32位无符号整数（处理可能的符号问题）
        argb_value = argb_value & 0xFFFFFFFF
        
        # 提取各个通道的值（小端序：最低字节是R，最高字节是A）
        red = argb_value & 0xFF           # 最低8位是Red
        green = (argb_value >> 8) & 0xFF  # 次低8位是Green
        blue = (argb_value >> 16) & 0xFF  # 第三字节是Blue
        alpha = (argb_value >> 24) & 0xFF # 最高8位是Alpha
        
        return (red, green, blue, alpha)

    def convert_semantic_ids_to_rgb(self, semantic_ids):
        """将32位语义ID转换为可视化的RGB图像，使用ARGB解码函数获取RGB颜色"""
        import numpy as np
        
        h, w = semantic_ids.shape
        rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 获取唯一ID
        unique_ids = np.unique(semantic_ids)
        print(f"场景中发现 {len(unique_ids)} 个不同的语义ID: {unique_ids}")
        
        # 为每个唯一ID分配颜色
        for semantic_id in unique_ids:
            # 创建掩码 - 找到所有属于当前semantic_id的像素
            mask = (semantic_ids == semantic_id)
            pixel_count = np.sum(mask)  # 统计像素数量
            
            if semantic_id == 0:  # 背景
                color = [0, 0, 0]
                print(f"语义ID {semantic_id} -> 背景 -> 黑色 (像素数: {pixel_count})")
            else:
                # 使用ARGB解码函数获取RGBA值，只使用RGB部分
                r, g, b, a = self.decode_argb_to_rgba(semantic_id)
                
                color = [r, g, b]
                print(f"语义ID {semantic_id} -> 解码RGB({r}, {g}, {b}) (Alpha: {a}, 像素数: {pixel_count})")
            
            # 将颜色应用到掩码区域
            rgb_image[mask] = color
        
        return rgb_image
        
    def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        # # 渲染一帧
        # rep.orchestrator.step()
        
        import json
        # 获取语义数据
        semantic_data = self.annotator_semantic.get_data()
        semantic_ids = semantic_data["data"]
        # info = semantic_data.get("info", {})
        print("semantic_data[data]", semantic_data["data"])
        print("semantic_data", semantic_data)
        id_to_labels = semantic_data.get('info', {}).get('idToLabels', {})

        # 生成唯一的JSON文件名
        # 以save_path为基础文件名，使用.json扩展名
        json_filename = get_unique_filename(save_path+"Json/json_"+light_intensity, extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")

        json_filename = get_unique_filename(save_path+"Json/json_"+"2", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"3", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"4", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"5", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"6", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"7", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"8", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"9", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"10", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"11", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
        json_filename = get_unique_filename(save_path+"Json/json_"+"12", extension=".json")
        # 将info保存到JSON文件
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(id_to_labels, f, ensure_ascii=False, indent=4)
        print(f"成功保存Json文件到: {json_filename}")
      



        file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
        rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids)
        image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"2", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"3", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"4", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"5", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"6", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"7", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"8", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"9", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"10", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"11", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Label/label_"+"12", ".png")
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")


    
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
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"2", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"3", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"4", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"5", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"6", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"7", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"8", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"9", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"10", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"11", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")

        file_name = get_unique_filename(save_path+"Depth/depth_"+"12", ".png")
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")