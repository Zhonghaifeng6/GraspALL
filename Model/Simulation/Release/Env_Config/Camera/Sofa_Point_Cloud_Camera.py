"""
Use Point_Cloud_Camera to generate pointcloud graph

pointcloud graph will be used to get which point to catch
"""

"""
Use Point_Cloud_Camera to generate pointcloud graph
pointcloud graph will be used to get which point to catch
"""

import numpy as np
import torch
from termcolor import cprint
import imageio
from isaacsim.sensors.camera import Camera
from isaacsim.core.utils.rotations import euler_angles_to_quat
from Env_Config.Utils_Project.utils import (
    get_collection_filename,
    get_unique_filename,
    furthest_point_sampling,
    write_ply,
)
import omni.replicator.core as rep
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
        
        # 新增：保存衣物对象引用，用于获取类别信息
        self.garment_wrapper = None

    def set_garment_wrapper(self, garment_wrapper):
        """设置衣物包装对象，用于获取类别信息"""
        self.garment_wrapper = garment_wrapper

    def initialize(self, garment_num:int):
        """
        add semantic objects to camera and add corresponding attribute to camera
        """
        self.camera.set_focal_length(4.25)
        
        # define semantic objects - 为每个衣物设置语义标签，包含类别信息
        for i in range(garment_num):
            semantic_type = "class"
            # 如果有衣物对象，使用其类别信息作为标签
            if self.garment_wrapper:
                category = self.garment_wrapper.get_garment_category_by_index(i)
                semantic_label = category.lower()  # 使用小写以匹配info格式
                print(f"设置衣物 {i} 的语义标签: {semantic_label}, 类别: {category}")
            else:
                semantic_label = f"garment_{i}"
                print(f"设置衣物 {i} 的语义标签: {semantic_label}")
            
            prim_path = f"/World/Garment/garment_{i}"
            rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
        
        # add corresponding attribute to camera
        self.camera.initialize()

        # get pointcloud annotator and attach it to camera
        self.render_product = rep.create.render_product(self.camera_prim_path, [512, 512])
        self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
        self.annotator_semantic = rep.AnnotatorRegistry.get_annotator(
            "semantic_segmentation", 
            init_params={"colorize": True}
        )
        self.camera.add_distance_to_image_plane_to_frame()
        self.annotator.attach(self.render_product)
        self.annotator_semantic.attach(self.render_product)

    def get_rgb_data(self):
        """获取RGB图像数据"""
        rgb_data = self.camera.get_rgb()
        return rgb_data

    def get_depth_data(self):
        """获取深度图像数据"""
        depth_data = self.camera.get_depth()
        return depth_data

    def get_semantic_data(self):
        """获取语义分割数据和info"""
        semantic_data = self.annotator_semantic.get_data()
        semantic_ids = semantic_data["data"]
        info = semantic_data.get("info", {})
        return semantic_ids, info

    def convert_semantic_ids_to_rgb(self, semantic_ids, info):
        """将打包的语义 ID 转换为 RGB 图像"""
        semantic_ids = np.asarray(semantic_ids)
        if semantic_ids.ndim == 3 and semantic_ids.shape[-1] >= 3:
            return semantic_ids[..., :3].astype(np.uint8)
        if semantic_ids.ndim != 2:
            raise ValueError(f"Unexpected semantic image shape: {semantic_ids.shape}")

        height, width = semantic_ids.shape
        rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 从 info 中提取 idToLabels
        id_to_labels = info.get('idToLabels', {})
        
        print(f"idToLabels: {id_to_labels}")
        
        # 将每个打包的 semantic_id 解码为 RGBA，然后匹配颜色
        unique_ids = np.unique(semantic_ids)
        print(f"Unique semantic IDs: {unique_ids[:10]}")  # 打印前10个
        
        for packed_id in unique_ids:
            # 解码打包的 RGBA 值
            # 格式: AABBGGRR (小端序)
            r = (packed_id & 0xFF)
            g = (packed_id >> 8) & 0xFF
            b = (packed_id >> 16) & 0xFF
            a = (packed_id >> 24) & 0xFF
            
            rgba_tuple = (r, g, b, a)
            rgba_str = f"({r}, {g}, {b}, {a})"
            
            print(f"Packed ID {packed_id} -> RGBA {rgba_str}")
            
            # 在 idToLabels 中查找匹配的颜色
            if rgba_str in id_to_labels:
                class_name = id_to_labels[rgba_str].get('class', 'unknown')
                print(f"  找到类别: {class_name}")
                
                # 跳过背景和未标记类别
                if class_name.upper() not in ['BACKGROUND', 'UNLABELLED']:
                    # 为这个类别分配 RGB 颜色
                    mask = (semantic_ids == packed_id)
                    rgb_image[mask] = [r, g, b]
                    pixel_count = np.sum(mask)
                    print(f"  类别 {class_name}: {pixel_count} 像素, RGB({r}, {g}, {b})")
        
        return rgb_image

    def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        """保存RGB图像"""
        if count is None:
            file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
        else:
            file_name = get_collection_filename(
                save_path, "RGB", "rgb", light_intensity, count, ".png"
            )
        rgb_data = self.get_rgb_data()
        image = Image.fromarray(rgb_data)
        image.save(file_name)
        print(f"成功保存RGB图像到: {file_name}")
        return file_name, rgb_data

    def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        """保存语义分割图像"""
        import json

        semantic_ids, info = self.get_semantic_data()
        rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        image = Image.fromarray(rgb_image)
        id_to_labels = info.get("idToLabels", {})
        illumination_ids = range(1, 13) if count is not None else (int(light_intensity),)
        first_label = None
        for illumination_id in illumination_ids:
            if count is None:
                label_filename = get_unique_filename(
                    save_path + f"Label/label_{illumination_id}", ".png"
                )
                json_filename = get_unique_filename(
                    save_path + f"Json/json_{illumination_id}", ".json"
                )
            else:
                label_filename = get_collection_filename(
                    save_path, "Label", "label", illumination_id, count, ".png"
                )
                json_filename = get_collection_filename(
                    save_path, "Json", "json", illumination_id, count, ".json"
                )
            image.save(label_filename)
            with open(json_filename, "w", encoding="utf-8") as file:
                json.dump(id_to_labels, file, ensure_ascii=False, indent=4)
            first_label = first_label or label_filename
        print(f"成功保存标签和Json，group_id={count}")
        return first_label, rgb_image

    def get_depth_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        """保存深度图像"""
        depth_data = np.asarray(self.get_depth_data(), dtype=np.float32)
        valid = np.isfinite(depth_data) & (depth_data > 0)
        depth_image = np.zeros(depth_data.shape, dtype=np.uint8)
        if np.any(valid):
            low = float(depth_data[valid].min())
            high = float(depth_data[valid].max())
            if high > low:
                depth_image[valid] = np.clip(
                    (depth_data[valid] - low) * 255.0 / (high - low), 0, 255
                ).astype(np.uint8)

        illumination_ids = range(1, 13) if count is not None else (int(light_intensity),)
        first_depth = None
        for illumination_id in illumination_ids:
            if count is None:
                file_name = get_unique_filename(
                    save_path + f"Depth/depth_{illumination_id}", ".png"
                )
            else:
                file_name = get_collection_filename(
                    save_path, "Depth", "depth", illumination_id, count, ".png"
                )
            imageio.imwrite(file_name, depth_image)
            first_depth = first_depth or file_name
        print(f"成功保存深度图，group_id={count}")
        return first_depth, depth_image

    def get_grasp_point_2d(self, save_visualization_path=None):
        """
        获取抓取点的2D坐标和深度值
        
        Returns:
            tuple or None: (x, y, depth) - 抓取点的2D坐标和深度值，如果失败返回 None
        """
        from Env_Config.Utils_Project.affordance import get_grasp_point_from_images
        
        # 获取RGB、mask和深度图像
        print("正在获取图像数据...")
        rgb_data = self.get_rgb_data()
        depth_data = self.get_depth_data()
        semantic_ids, info = self.get_semantic_data()
        mask_data = self.convert_semantic_ids_to_rgb(semantic_ids, info)
        
        # 调用affordance函数获取抓取点
        print("正在计算抓取点...")
        try:
            grasp_point = get_grasp_point_from_images(
                rgb=rgb_data,
                mask=mask_data,
                depth=depth_data,
                info=info,
                sigma=15,
                output_path=save_visualization_path
            )
            print(f"抓取点计算成功: x={grasp_point[0]}, y={grasp_point[1]}, depth={grasp_point[2]:.2f}")
            return grasp_point
        except ValueError as e:
            error_msg = str(e)
            print(f"计算抓取点时出错: {error_msg}")
            
            # 修改：检查是否是语义分割失败错误
            if "SEMANTIC_FAILURE" in error_msg:
                print("检测到语义分割失败，返回 None 以触发退出流程")
                return None
            else:
                # 其他错误继续抛出
                raise
        except Exception as e:
            print(f"计算抓取点时发生未知错误: {e}")
            raise


    
    def convert_2d_to_3d(self, point_2d, depth_value):
        """
        将2D图像坐标转换为3D世界坐标
        
        Args:
            point_2d: (x, y) 2D图像坐标
            depth_value: 该点的深度值
            
        Returns:
            np.ndarray: (X, Y, Z) 3D世界坐标
        """
        # 准备输入数据 - 必须使用 torch.Tensor
        # API 要求: points_2d shape 为 (n, 2)，depth shape 为 (n,)
        points_2d = torch.tensor([[point_2d[0], point_2d[1]]], dtype=torch.float32)  # shape: (1, 2)
        depth = torch.tensor([depth_value], dtype=torch.float32)  # shape: (1,)
        
        print(f"转换2D到3D: points_2d={points_2d}, depth={depth}")
        
        # 调用 Isaac Sim 的相机函数进行转换
        # 根据官方文档，参数名为 points_2d 和 depth
        points_3d = self.camera.get_world_points_from_image_coords(
            points_2d=points_2d,  # torch.Tensor, shape: (n, 2)
            depth=depth,          # torch.Tensor, shape: (n,)
            # device='cpu'          # 可选参数
        )
        
        print(f"转换结果类型: {type(points_3d)}, shape: {points_3d.shape}")
        
        # 转换为 numpy array
        if torch.is_tensor(points_3d):
            points_3d = points_3d.cpu().numpy()
            print(f"转换为 numpy 后: {points_3d}")
        
        # 返回第一个点的3D坐标，shape: (3,)
        return points_3d[0]

    def get_point_cloud_data(self):
        """获取当前场景的点云数据"""
        pointcloud_data = self.annotator.get_data()
        if pointcloud_data is None:
            print("警告: 点云数据为空")
            return None
        return pointcloud_data

    def has_garments_in_scene(self):
        """
        检查场景中是否还有衣物
        
        Returns:
            bool: 如果点云中还有衣物返回True，否则返回False
        """
        pointcloud_data = self.get_point_cloud_data()
        if pointcloud_data is None:
            return False
        
        points = pointcloud_data.get("data", None)
        if points is None or len(points) < 100:  # 阈值可以根据实际情况调整
            print("场景中衣物点云为空或数量很少，判定为无衣物")
            return False
        
        return True

    def find_nearest_point_in_pointcloud(self, target_3d_point):
        """
        在点云中找到距离目标3D坐标最近的点
        
        Args:
            target_3d_point: np.ndarray, shape (3,) - 目标3D坐标
            
        Returns:
            np.ndarray: shape (3,) - 点云中最近点的3D坐标
        """
        pointcloud_data = self.get_point_cloud_data()
        if pointcloud_data is None:
            raise ValueError("无法获取点云数据")
        
        points = pointcloud_data.get("data", None)
        if points is None or len(points) == 0:
            raise ValueError("点云数据为空")
        
        # 如果points是torch tensor，转换为numpy
        if torch.is_tensor(points):
            points = points.cpu().numpy()
        
        # 计算所有点到目标点的距离
        distances = np.linalg.norm(points - target_3d_point, axis=1)
        
        # 找到最近点的索引
        nearest_idx = np.argmin(distances)
        nearest_point = points[nearest_idx]
        
        print(f"目标点: {target_3d_point}")
        print(f"最近点: {nearest_point}, 距离: {distances[nearest_idx]:.4f}")
        
        return nearest_point

    def get_grasp_point(self, save_visualization_path=None):
        """
        获取完整的抓取点（3D坐标）
        这是主要的对外接口，返回形式与get_random_point一致
        
        Args:
            save_visualization_path: 可选，保存可视化结果的路径
            
        Returns:
            np.ndarray: shape (1, 3) - 抓取点的3D坐标，如果失败返回 None
        """
        # Step 1: 获取2D抓取点和深度
        result_2d = self.get_grasp_point_2d(save_visualization_path+".png")
        
        # 修改：检查2D抓取点是否获取失败
        if result_2d is None:
            print("2D抓取点获取失败，无法继续计算3D坐标")
            return None
        
        x_2d, y_2d, depth = result_2d
        
        # Step 2: 转换为3D坐标
        grasp_point_3d = self.convert_2d_to_3d((x_2d, y_2d), depth)
        
        # Step 3: 在点云中找到最近的点
        nearest_point = self.find_nearest_point_in_pointcloud(grasp_point_3d)
        
        # 返回形状为 (1, 3) 的数组，与 get_random_point 保持一致
        return nearest_point.reshape(1, 3)

    def save_point_cloud(self, sample_flag=True, sample_num=4096, save_flag=True, save_path="pointcloud"):
        """保存点云数据"""
        pointcloud_data = self.get_point_cloud_data()
        if pointcloud_data is None:
            return
        
        points = pointcloud_data.get("data", None)
        if points is None:
            return
        
        if torch.is_tensor(points):
            points = points.cpu().numpy()
        
        if sample_flag and len(points) > sample_num:
            indices = furthest_point_sampling(points, sample_num)
            points = points[indices]
        
        if save_flag:
            filename = get_unique_filename(save_path, ".ply")
            write_ply(points, filename)
            print(f"点云已保存到: {filename}")

### HWS注释1，下面代码是可以正常运行的，但是不能实现抓取policy，接下来将对相机进行改动，以支持policy
# """
# Use Point_Cloud_Camera to generate pointcloud graph

# pointcloud graph will be used to get which point to catch
# """

# import sys

# sys.path.append("Env_Config/")
# import numpy as np
# import torch
# from termcolor import cprint
# import imageio
# from Model.pointnet2_Retrieve_Model import Retrieve_Model as Aff_Model
# from Model.pointnet2_Place_Model import Place_Model
# from Model.pointnet2_Pick_Model import Pick_Model
# from omni.isaac.sensor import Camera

# from omni.isaac.core.utils.rotations import euler_angles_to_quat
# from Utils_Project.utils import (
#     get_unique_filename,
#     record_success_failure,
#     write_ply,
#     furthest_point_sampling,
#     write_ply_with_colors,
#     write_rgb_image,
#     write_depth_image,
# )
# import omni.replicator.core as rep
# import random

# from PIL import Image

# class Point_Cloud_Camera:
#     def __init__(
#         self,
#         camera_position,
#         camera_orientation,
#         frequency=20,
#         resolution=(512, 512),
#         prim_path="/World/point_cloud_camera",
#         garment_num: int = 1,
#         retrieve_model_path=None,
#         place_model_path=None,
#         pick_model_path=None,
#     ):
#         # define camera parameters
#         self.camera_position = camera_position
#         self.camera_orientation = camera_orientation
#         self.frequency = frequency
#         self.resolution = resolution
#         self.camera_prim_path = prim_path
#         self.camera = Camera(
#             prim_path=self.camera_prim_path,
#             position=self.camera_position,
#             orientation=self.camera_orientation,
#             frequency=self.frequency,
#             resolution=self.resolution,
#             )
#         self.camera.set_world_pose(
#             self.camera_position,
#             self.camera_orientation,
#             camera_axes="usd"
#             )
#         # self.initialize(garment_num)
#         self.retrieve_model_path = retrieve_model_path
#         self.place_model_path = place_model_path
#         self.pick_model_path = pick_model_path
        
#         # 新增：保存衣物对象引用，用于获取类别信息
#         self.garment_wrapper = None

#     def set_garment_wrapper(self, garment_wrapper):
#         """设置衣物包装对象，用于获取类别信息"""
#         self.garment_wrapper = garment_wrapper

#     def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
#         """
#         add semantic objects to camera and add corresponding attribute to camera
#         In this way, camera will generate cloud_point of semantic objects.
#         """
#         self.camera.set_focal_length(4.25)
#         print("self.garment_wrapper", self.garment_wrapper)
#         # define semantic objects - 为每个衣物设置语义标签，包含类别信息
#         for i in range(garment_num):
#             semantic_type = "class"
#             # 如果有衣物对象，使用其类别信息作为标签
#             if self.garment_wrapper:
#                 category = self.garment_wrapper.get_garment_category_by_index(i)
#                 semantic_label = f"{category}"
#                 print(f"设置衣物 {i} 的语义标签: {semantic_label}, 类别: {category}")
#             else:
#                 semantic_label = f"garment_{i}"
#                 print(f"设置衣物 {i} 的语义标签: {semantic_label}")
            
#             prim_path = f"/World/Garment/garment_{i}"
#             rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
        
#         # add corresponding attribute to camera
#         self.camera.initialize()

#         # 因为我们已经在上面的循环中处理了所有衣物的语义标签
#          # get pointcloud annotator and attach it to camera
#         self.render_product = rep.create.render_product(self.camera_prim_path, [512, 512])
#         self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
#         self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}) 
#         # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation")
#         self.annotator_bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_3d")
#         self.camera.add_distance_to_image_plane_to_frame()
#         self.annotator.attach(self.render_product)
#         self.annotator_semantic.attach(self.render_product)
#         self.annotator_bbox.attach(self.render_product)

#     # def get_category_color_mapping(self):
#     #     """定义不同衣物类别对应的颜色"""
#     #     category_colors = {
#     #         "Glove": [255, 0, 0],       # 红色 - 连衣裙
#     #         "Tops": [0, 255, 0],        # 绿色 - 上衣
#     #         "Trousers": [0, 0, 255],    # 蓝色 - 裤子
#     #         "Hat": [255, 255, 0],     # 黄色 - 裙子
#     #         "Scarf": [255, 0, 255], # 紫色 - 围巾/领带
#     #         "Tie": [0, 255, 255], # 青色 - 连体衣
#     #         "Hat": [255, 128, 0],       # 橙色 - 帽子
#     #         "Socks": [128, 0, 255],     # 紫蓝色 - 袜子
#     #         "UnderPants": [128, 128, 128], # 灰色 - 内衣
#     #         "Unknown": [0, 0, 0],       # 黑色 - 未知类别
#     #     }
#     #     return category_colors

#     def convert_semantic_ids_to_rgb(self, semantic_ids, info):
#         """将32位语义ID转换为可视化的RGB图像，根据衣物类别着色"""
#         import numpy as np
        
#         h, w = semantic_ids.shape
#         rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
#         # 获取唯一ID
#         unique_ids = np.unique(semantic_ids)
#         print(f"场景中发现 {len(unique_ids)} 个不同的语义ID")
        
#         # 获取类别颜色映射
#         category_colors = self.get_category_color_mapping()
        
#         # 为每个唯一ID分配颜色
#         for semantic_id in unique_ids:
#             print("semantic_id", semantic_id)
#             # 创建掩码
#             mask = (semantic_ids == semantic_id)
#             pixel_count = np.sum(mask)
            
#             # 确定颜色
#             if semantic_id == 0:  # 背景
#                 color = [0, 0, 0]
#                 print(f"语义ID {semantic_id} -> 背景 -> 颜色 {color} (像素数: {pixel_count})")
#             else:
#                 # 根据semantic_id直接获取对应的garment_index
#                 # semantic_id通常从1开始，对应garment_index从0开始
#                 garment_index = semantic_id - 1
                
#                 if (self.garment_wrapper and 
#                     0 <= garment_index < len(self.garment_wrapper.garment_categories)):
#                     category = self.garment_wrapper.garment_categories[garment_index]
#                     color = category_colors.get(category, category_colors["Unknown"])
#                     print(f"语义ID {semantic_id} -> 衣物索引 {garment_index} -> 类别 {category} -> 颜色 {color} (像素数: {pixel_count})")
#                 else:
#                     # 如果没有类别信息或索引超出范围，使用默认颜色
#                     default_colors = [
#                         [255, 0, 0], [0, 255, 0], [0, 0, 255], 
#                         [255, 255, 0], [255, 0, 255], [0, 255, 255],
#                         [128, 128, 128], [255, 128, 0]
#                     ]
#                     color_idx = garment_index % len(default_colors) if garment_index >= 0 else 0
#                     color = default_colors[color_idx]
#                     print(f"语义ID {semantic_id} -> 未知类别 -> 颜色 {color} (像素数: {pixel_count})")
            
#             rgb_image[mask] = color
        
#         return rgb_image

#     def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         import json
#         # # 获取语义数据
#         semantic_data = self.annotator_semantic.get_data()
#         semantic_ids = semantic_data["data"]
#         info = semantic_data.get("info", {})

#         # # 生成唯一的JSON文件名
#         # # 以save_path为基础文件名，使用.json扩展名
#         # json_filename = get_unique_filename(save_path+"Json/json_"+light_intensity, extension=".json")
#         # # 将info保存到JSON文件
#         # with open(json_filename, 'w', encoding='utf-8') as f:
#         #     # 处理 numpy/非常规类型，避免 "Object of type ndarray is not JSON serializable"
#         #     def _json_default(o):
#         #         try:
#         #             import numpy as np
#         #             if isinstance(o, (np.integer, np.floating, np.bool_)):
#         #                 return o.item()
#         #             if isinstance(o, np.ndarray):
#         #                 return o.tolist()
#         #         except Exception:
#         #             pass
#         #         # 尝试将其他非常规类型转换为字符串，保证不报错
#         #         return str(o)

#         #     json.dump(info, f, ensure_ascii=False, indent=4, default=_json_default)
#         # print(f"成功保存Json文件到: {json_filename}")

#         file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
#         rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # write_rgb_image(rgb_image, file_name)
#         image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

    
#     def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
#         rgb_data = self.camera.get_rgb()
#         image = Image.fromarray(rgb_data)
#         image.save(file_name)
#         print(f"成功保存RGB图像到: {file_name}")

    
#     def get_depth_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
#         depth_data = self.camera.get_depth()
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")
### HWS注释1结束
        
