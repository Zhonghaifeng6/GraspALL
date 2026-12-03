"""
Use Point_Cloud_Camera to generate pointcloud graph

pointcloud graph will be used to get which point to catch
"""

import sys

sys.path.append("Env_Config/")
import numpy as np
import torch

from termcolor import cprint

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
)
import omni.replicator.core as rep
import random

# 新增
from PIL import Image
import imageio
import json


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
        # define camera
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
        # 新增：保存semantic_id到garment_index的映射
        self.semantic_id_to_garment_index = {}

    def initialize(self, garment_num: int):
        """
        add semantic objects to camera and add corresponding attribute to camera
        In this way, camera will generate cloud_point of semantic objects.
        """
        # print(self.camera.get_focal_length())

        self.camera.set_focal_length(4.25)

        # define semantic objects
        # for i in range(garment_num):
        #     semantic_type = "class"
        #     semantic_label = (
        #         f"garment_{i}"  # The label you would like to assign to your object
        #     )
        #     prim_path = f"/World/Garment/garment_{i}"  # the path to your prim object
        #     rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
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
        self.camera.add_distance_to_image_plane_to_frame()
        
        # get pointcloud annotator and attach it to camera
        self.render_product = rep.create.render_product(
            self.camera_prim_path, [512, 512]
        )
        self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
        self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation")
        self.annotator_bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_3d")

        self.annotator.attach(self.render_product)
        self.annotator_semantic.attach(self.render_product)
        self.annotator_bbox.attach(self.render_product)

        
    def set_garment_wrapper(self, garment_wrapper):
        """设置衣物包装对象，用于获取类别信息"""
        print("garment_wrapper", garment_wrapper)
        self.garment_wrapper = garment_wrapper

    def get_point_cloud_data(self, sample_flag: bool = False, sample_num: int = 1024):
        """
        get point_cloud's data and color of each point
        """
        # get point_cloud data
        self.data = self.annotator.get_data()
        self.point_cloud = self.data["data"]
        if len(self.point_cloud) == 0:
            cprint("No point cloud data", "red")
            return None, None
        self.colors = self.data["info"]["pointRgb"].reshape((-1, 4))
        self.semantic_data = self.data["info"]["pointSemantic"]
        # if sample_flag is True, sample the point_cloud
        if sample_flag:
            self.point_cloud, self.colors, self.semantic_data = furthest_point_sampling(
                points=self.point_cloud,
                colors=self.colors,
                semantics=self.semantic_data,
                n_samples=sample_num,
            )

        return self.point_cloud, self.colors

    def save_point_cloud(
        self,
        sample_flag=True,
        sample_num=4096,
        save_flag=False,
        save_path="data/pointcloud/pointcloud",
    ):
        # get point_cloud data
        self.get_point_cloud_data(sample_flag=sample_flag, sample_num=sample_num)
        # save point_cloud data to .ply file

        file_name, count = get_unique_filename(save_path, extension=".ply")
        if save_flag:
            write_ply_with_colors(
                points=self.point_cloud, colors=self.colors, filename=file_name
            )

        return file_name, count

    def save_pc(
        self, pointcloud, colors, save_path="data/pointcloud/pointcloud", count=None
    ):
        if count is None:
            file_name, count = get_unique_filename(save_path, extension=".ply")
        else:
            file_name = f"{save_path}_{count}.ply"
        write_ply_with_colors(points=pointcloud, colors=colors, filename=file_name)

        return file_name, count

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

    # def convert_semantic_ids_to_rgb(self, semantic_ids):
    #     """将32位语义ID转换为可视化的RGB图像，使用ARGB解码函数获取RGB颜色"""
    #     import numpy as np
        
    #     h, w = semantic_ids.shape
    #     rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
    #     # 获取唯一ID
    #     unique_ids = np.unique(semantic_ids)
    #     print(f"场景中发现 {len(unique_ids)} 个不同的语义ID: {unique_ids}")
        
    #     # 为每个唯一ID分配颜色
    #     for semantic_id in unique_ids:
    #         # 创建掩码 - 找到所有属于当前semantic_id的像素
    #         mask = (semantic_ids == semantic_id)
    #         pixel_count = np.sum(mask)  # 统计像素数量
            
    #         if semantic_id == 0:  # 背景
    #             color = [0, 0, 0]
    #             print(f"语义ID {semantic_id} -> 背景 -> 黑色 (像素数: {pixel_count})")
    #         else:
    #             # 使用ARGB解码函数获取RGBA值，只使用RGB部分
    #             r, g, b, a = self.decode_argb_to_rgba(semantic_id)
                
    #             color = [r, g, b]
    #             print(f"语义ID {semantic_id} -> 解码RGB({r}, {g}, {b}) (Alpha: {a}, 像素数: {pixel_count})")
            
    #         # 将颜色应用到掩码区域
    #         rgb_image[mask] = color
        
    #     return rgb_image
    def convert_semantic_ids_to_rgb(self, semantic_ids):
        """
        将32位语义ID转换为可视化的RGB图像。
        已知语义ID为固定的 1, 2, 3, 4, 5, 6，直接映射到预设的高区分度颜色。
        """
        import numpy as np
        
        h, w = semantic_ids.shape
        rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 1. 定义语义ID到RGB颜色的映射字典
        # 颜色选择了区分度较高的红、绿、蓝、紫、橙
        color_map = {
            0: [0, 0, 0],         # 黑色 (如果存在ID为0的背景)
            1: [0, 0, 0],         # 黑色
            2: [255, 0, 0],       # 红色
            3: [0, 255, 0],       # 绿色
            4: [0, 0, 255],       # 蓝色
            5: [128, 0, 128],     # 紫色
            6: [255, 165, 0]      # 橙色
        }
        
        # 获取唯一ID并打印信息
        unique_ids = np.unique(semantic_ids)
        print(f"场景中发现 {len(unique_ids)} 个不同的语义ID: {unique_ids}")
        
        # 2. 遍历每个唯一ID并应用颜色
        for semantic_id in unique_ids:
            # 检查ID是否在我们的映射字典中
            if semantic_id not in color_map:
                print(f"警告: 发现未在映射中定义的语义ID {semantic_id}，将使用默认颜色(黑色)。")
                color = [0, 0, 0]
            else:
                color = color_map[semantic_id]
            
            # 创建掩码并统计像素
            mask = (semantic_ids == semantic_id)
            pixel_count = np.sum(mask)
            
            # 打印映射信息
            # 修改后的代码
            key_list = list(color_map.keys())
            color_name = ["黑色", "红色", "绿色", "蓝色", "紫色", "橙色"][key_list.index(semantic_id)] if semantic_id in color_map else "黑色"
            print(f"语义ID {semantic_id} -> {color_name} {color} (像素数: {pixel_count})")
            
            # 将颜色应用到掩码区域
            rgb_image[mask] = color
        
        return rgb_image

    def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        # 获取语义数据
        semantic_data = self.annotator_semantic.get_data()
        semantic_ids = semantic_data["data"]
        print("semantic_data:", semantic_ids)
        file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
        rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids)
        # write_rgb_image(rgb_image, file_name)
        image = Image.fromarray(rgb_image)
        image.save(file_name)
        print(f"成功保存标签图像到: {file_name}")

    def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
        rgb_data = self.camera.get_rgb()
        image = Image.fromarray(rgb_data)
        image.save(file_name)
        print(f"成功保存RGB图像到: {file_name}")

    
    def get_depth_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
        file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
        depth_data = self.camera.get_depth()
        imageio.imwrite(file_name, depth_data)
        print(f"成功保存深度图像到: {file_name}")


    def get_random_point(self):
        """
        get random points from point_cloud graph to pick
        return pick_point
        """
        cprint("Get random point", "green")
        point_nums = self.point_cloud.shape[0]
        self.pick_num = random.sample(range(point_nums), 1)
        pick_points = self.point_cloud[self.pick_num]
        return pick_points

    def get_model_point(self):
        print(self.point_cloud.shape)
        input = self.point_cloud.reshape(1, -1, 3)
        print(input.shape)
        print("ready to put data into model")
        input = torch.from_numpy(input).float().cuda()
        # output = self.model(input.transpose(2, 1))
        output = self.model(input)

        max_value, indices = torch.max(output, dim=1, keepdim=False)
        print(max_value)
        self.pick_num = indices
        print(self.point_cloud[indices])
        print("get point from model")
        self.pick_num = self.pick_num.cpu().numpy()
        print(self.pick_num, type(self.pick_num))
        return self.point_cloud[indices]

    def get_pc_ratio(self):
        """
        get ratio of point cloud that is greater than 0.95
        """
        input = self.point_cloud.reshape(1, -1, 3)
        input = torch.from_numpy(input).float().cuda()
        output = self.model(input)
        count_greater_than_0_95 = (output > 0.95).sum().item()
        ratio_greater_than_0_95 = count_greater_than_0_95 / output.numel()
        return ratio_greater_than_0_95

    def get_place_point(self, pc, pick_point):
        """
        get place point from place model
        """
        input_pick_pc = pc
        input_pick_pc[0] = pick_point
        input_pick_pc = torch.from_numpy(input_pick_pc).float().cuda().unsqueeze(0)
        input_place_pc = torch.from_numpy(pc).float().cuda().unsqueeze(0)
        output = self.place_model(
            input_pick_pc.transpose(2, 1), input_place_pc.transpose(2, 1)
        )
        max_value, indices = torch.max(output, dim=1, keepdim=False)
        print(max_value)
        print(indices)
        print("get place point from model")
        return pc[indices]

    def get_pick_point(self, pc):
        """
        get pick point from pick model
        """
        input_pc = torch.from_numpy(pc).float().cuda().unsqueeze(0)
        output = self.pick_model(input_pc.transpose(2, 1))
        max_value, indices = torch.max(output, dim=1, keepdim=False)
        print(max_value)
        print(indices)
        print("get pick point from model")
        return pc[indices]

    def get_cloth_picking(self):
        # self.semantic_data=self.data["info"]['pointSemantic']
        self.semantic_id = self.semantic_data[self.pick_num]
        self.seg = self.annotator_semantic.get_data()["info"]["idToLabels"]
        # print(self.semantic_id)
        # print(self.seg)
        # print(self.seg.get(str(int(self.semantic_id[0]))))
        return self.seg.get(str(int(self.semantic_id[0])))["class"]

    def get_occlusion(self):
        data = self.annotator_bbox.get_data()
        semanticid = data["data"]["semanticId"]
        occlusion_ratios = data["data"]["occlusionRatio"]
        print(occlusion_ratios)
        print(semanticid)