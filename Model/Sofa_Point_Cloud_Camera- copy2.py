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
#         # define camera
#         # self.camera = Camera(
#         #     prim_path=self.camera_prim_path,
#         #     position=self.camera_position,
#         #     # orientation=euler_angles_to_quat(self.camera_orientation, degrees=True),
#         #     orientation=self.camera_orientation,
#         #     frequency=self.frequency,
#         #     resolution=self.resolution,
#         # )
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

#     def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
#         """
#         add semantic objects to camera and add corresponding attribute to camera
#         In this way, camera will generate cloud_point of semantic objects.
#         """
#         self.camera.set_focal_length(4.25)
#         # define semantic objects
#         for i in range(garment_num):
#             semantic_type = "class"
#             semantic_label = (
#                 f"garment_{i}"  # The label you would like to assign to your object
#             )
#             prim_path = f"/World/Garment/garment_{i}"  # the path to your prim object
#             rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
#         # add corresponding attribute to camera
#         self.camera.initialize()
#         # choose whether add pointcloud attribute or not 
#         if segment_pc_enable:
#             for path in segment_prim_path_list:
#                 semantic_type = "class"
#                 semantic_label = path.split("/")[-1]
#                 print(semantic_label)
#                 prim_path = path
#                 print(prim_path)
#                 rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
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

#         # self.camera_view = CameraView(
#         #     prim_paths_expr="/World/Camera_*",
#         #     name="multi_camera_view"
#         # )

            
#             # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation")

            


            
            



#         # # load model
#         # self.model = Aff_Model(normal_channel=False).cuda()
#         # if self.retrieve_model_path is None:
#         #     self.model.load_state_dict(
#         #         torch.load("Env_Config/Model/sofa_retrieve_model_finetuned.pth")
#         #     )
#         # else:
#         #     self.model.load_state_dict(torch.load(self.retrieve_model_path))
#         # self.model.eval()

#         # # load place model
#         # self.place_model = Place_Model(normal_channel=False).cuda()
#         # if self.place_model_path is None:
#         #     self.place_model.load_state_dict(
#         #         torch.load("Env_Config/Model/sofa_place_model_finetuned.pth")
#         #     )
#         # else:
#         #     self.place_model.load_state_dict(torch.load(self.place_model_path))
#         # self.place_model.eval()

#         # self.pick_model = Pick_Model(normal_channel=False).cuda()
#         # if self.pick_model_path is None:
#         #     self.pick_model.load_state_dict(
#         #         torch.load("Env_Config/Model/sofa_pick_model_finetuned.pth")
#         #     )
#         # else:
#         #     self.pick_model.load_state_dict(torch.load(self.pick_model_path))
#         # self.pick_model.eval()

#     def get_point_cloud_data(self, sample_flag: bool = False, sample_num: int = 1024):
#         """
#         get point_cloud's data and color of each point
#         """
#         # get point_cloud data
#         self.data = self.annotator.get_data()
#         self.point_cloud = self.data["data"]
#         if len(self.point_cloud) == 0:
#             cprint("No point cloud data", "red")
#             return None, None
#         self.colors = self.data["info"]["pointRgb"].reshape((-1, 4))
#         self.semantic_data = self.data["info"]["pointSemantic"]
#         # print(self.semantic_data)
#         # print("self.semantic_data的尺度（形状）为：", self.semantic_data.shape)
#         # if sample_flag is True, sample the point_cloud
#         if sample_flag:
#             self.point_cloud, self.colors, self.semantic_data = furthest_point_sampling(
#                 points=self.point_cloud,
#                 colors=self.colors,
#                 semantics=self.semantic_data,
#                 n_samples=sample_num,
#             )

#         return self.point_cloud, self.colors

#     def save_point_cloud(
#         self,
#         sample_flag=True,
#         sample_num=4096,
#         save_flag=False,
#         save_path="data/pointcloud/pointcloud",
#     ):
#         # get point_cloud data
#         self.get_point_cloud_data(sample_flag=sample_flag, sample_num=sample_num)
#         # save point_cloud data to .ply file

#         file_name, count = get_unique_filename(save_path, extension=".ply")
#         if save_flag:
#             write_ply_with_colors(
#                 points=self.point_cloud, colors=self.colors, filename=file_name
#             )

#         return file_name, count

#     def save_pc(
#         self, pointcloud, colors, save_path="data/pointcloud/pointcloud", count=None
#     ):
#         if count is None:
#             file_name, count = get_unique_filename(save_path, extension=".ply")
#         else:
#             file_name = f"{save_path}_{count}.ply"
#         write_ply_with_colors(points=pointcloud, colors=colors, filename=file_name)

#         return file_name, count

#     # def get_rgb_graph(self, save_path="data/rgb/rgb", count=None):
#     #     # print("data[semantic_segmentation]")
#     #     # print(data["semantic_segmentation"])
#     #     # print("self.camera._current_frame[semantic_segmentation]")
#     #     # print(self._custom_annotators["semantic_segmentation"])

#     #     # rgb_data = self.camera.get_rgb()
#     #     # if count is None:
#     #     #     file_name = get_unique_filename(save_path, ".png")
#     #     # else:
#     #     #     file_name = f"{save_path}_{count}.png"
#     #     # write_rgb_image(rgb_data, file_name)

#     #     # import os
#     #     # frame_data = self.camera.get_current_frame()
#     #     # print(frame_data.keys())

#     #     # self.data = self.annotator.get_data()
#     #     # # print(self.data["data"].keys())
#     #     # print(self.data["info"].keys())
#     #     rep.orchestrator.step() 
#     #     self.semantic_data = self.annotator_semantic.get_data()
#     #     self.semantic = self.semantic_data["data"]
#     #     print("idTolabels:", self.semantic_data["info"])
#     #     # print(self.semantic_data)
#     #     # print(self.semantic_data.keys())
#     #     print("self.semantic:")
#     #     print(self.semantic)
#     #     # print("self.semantic.keys():")
#     #     # print(self.semantic.keys())
#     #     print("维度:", self.semantic.shape)

#     #     file_name = get_unique_filename("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask_", ".png")
#     #     write_rgb_image(self.semantic, file_name)


#     #     # semantic_data = frame_data.get("semantic_segmentation")  # 使用 get 方法
        
#     #     # # 或者 semantic_data = frame_data["semantic_segmentation"]  # 直接通过键获取
#     #     # output_dir = "/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask"
#     #     # os.makedirs(output_dir, exist_ok=True)
#     #     # # 假设semantic_img是要保存的语义分割图像数据
#     #     # with open(os.path.join(output_dir, "semantic_segmentation.png"), "wb") as f:
#     #     #     f.write(semantic_data)

#     #     # return file_name

#     def convert_semantic_ids_to_rgb(self, semantic_ids, info):
#         """将32位语义ID转换为可视化的RGB图像"""
#         import numpy as np
        
#         h, w = semantic_ids.shape
#         rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
#         # 获取唯一ID
#         unique_ids = np.unique(semantic_ids)
#         print(f"场景中发现 {len(unique_ids)} 个不同的语义ID")
        
#         # 预定义颜色（确保有足够的颜色）
#         colors = np.array([
#             [0, 0, 0],         # ID 1: 黑色（背景）
#             [255, 0, 0],       # ID 2: 红色
#             [0, 255, 0],       # ID 3: 绿色
#             [0, 0, 255],       # ID 4: 蓝色
#             [255, 255, 0],     # ID 5: 黄色
#             [255, 0, 255],     # ID 6: 品红色
#             [0, 255, 255],     # ID 7: 青色
#             [128, 128, 128],   # ID 8: 灰色
#         ], dtype=np.uint8)
        
#         # 为每个唯一ID分配颜色
#         for i, semantic_id in enumerate(unique_ids):
#             # 创建掩码
#             mask = (semantic_ids == semantic_id)
#             pixel_count = np.sum(mask)
            
#             # 分配颜色
#             color_idx = i % len(colors)
#             rgb_image[mask] = colors[color_idx]
            
#             print(f"语义ID {semantic_id} -> 颜色 {colors[color_idx]} (像素数: {pixel_count})")
        
#         return rgb_image

#     def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         # print("=== 开始语义分割处理 ===")
        
#         # 渲染一帧
#         rep.orchestrator.step()
        
#         # 获取语义数据
#         semantic_data = self.annotator_semantic.get_data()
#         semantic_ids = semantic_data["data"]
#         info = semantic_data.get("info", {})
        
#         # print(f"原始数据: 形状={semantic_ids.shape}, 类型={semantic_ids.dtype}")
#         # print(f"唯一ID: {np.unique(semantic_ids)}")
        
#         # 转换为RGB
        
        
#         # print(f"转换后: 形状={rgb_image.shape}, 类型={rgb_image.dtype}")
#         # print(f"RGB范围: {rgb_image.min()} 到 {rgb_image.max()}")
        
#         # # 验证图像不全为0
#         # if rgb_image.max() == 0:
#         #     print("警告: 图像全为黑色！")
#         #     return None
        
#         # 保存图像
#         file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
#         rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         write_rgb_image(rgb_image, file_name)
#         print(f"成功保存到: {file_name}")

#         file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
#         rgb_data = self.camera.get_rgb()
#         write_rgb_image(rgb_data, file_name)
#         print(f"成功保存到: {file_name}")
        
#         file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
#         depth_data = self.camera.get_depth()
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存到: {file_name}")

        
        


#     # def get_rgb_graph(self, save_path="data/rgb/rgb", count=None):
#     #     rep.orchestrator.step()
        
#     #     # 确保获取彩色化的语义分割
#     #     # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator(
#     #     #     "semantic_segmentation",
#     #     #     init_params={"colorize": True}
#     #     # )
        
#     #     semantic_data = self.annotator_semantic.get_data()

#     #     semantic = semantic_data["data"]
    
#     #     print("=== 数据诊断 ===")
#     #     print(f"数据形状: {semantic.shape}")
#     #     print(f"数据类型: {semantic.dtype}")
#     #     print(f"数值范围: {semantic.min()} 到 {semantic.max()}")
#     #     print(f"唯一值数量: {len(np.unique(semantic))}")
#     #     print(f"前10个唯一值: {np.unique(semantic)[:10]}")
        
#     #     # 检查是否有多个通道
#     #     if len(semantic.shape) == 3:
#     #         print(f"通道数: {semantic.shape[2]}")
#     #         for i in range(semantic.shape[2]):
#     #             print(f"通道{i}范围: {semantic[:,:,i].min()} 到 {semantic[:,:,i].max()}")
        
#     #     # # 检查数据格式
#     #     # print("数据键:", semantic_data.keys())
#     #     # print("Info:", semantic_data.get("info", {}))
        
#     #     # # 获取彩色化数据
#     #     # if "colorized" in semantic_data:
#     #     #     semantic_rgb = semantic_data["colorized"]  # RGB格式
#     #     # else:
#     #     #     semantic_rgb = semantic_data["data"]  # 可能已经是RGB格式
        
#     #     # print("彩色语义分割形状:", semantic_rgb.shape)
#     #     # print("数据类型:", semantic_rgb.dtype)
#     #     # print("数值范围:", semantic_rgb.min(), "到", semantic_rgb.max())
        
#     #     # # 保存图像
#     #     # file_name = get_unique_filename("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask_", ".png")
#     #     # write_rgb_image(semantic_rgb, file_name)

#     def get_depth_graph(self, save_path="data/depth/depth", count=None):
#         # get rgb data
        
#         print(self.camera.get_depth())

#         depth_data = self.camera.get_depth()
#         # print(depth_data)
#         # print(type(depth_data))
#         # print(getattr(depth_data, "dtype", None))
#         if count is None:
#             file_name = get_unique_filename(save_path, ".png")
#         else:
#             file_name = f"{save_path}_{count}.png"
#         # # import numpy as np
#         # # # 假设 depth_data 是 wp.types.array 类型，将其转换为 np.ndarray
#         # # if not isinstance(depth_data, np.ndarray):
#         # #     depth_data = depth_data.numpy()
#         imageio.imwrite(file_name, depth_data)
#         # write_depth_image(depth_data, file_name)
#         return file_name


        
#     def get_random_point(self):
#         """
#         get random points from point_cloud graph to pick
#         return pick_point
#         """
#         cprint("Get random point", "green")
#         point_nums = self.point_cloud.shape[0]
#         self.pick_num = random.sample(range(point_nums), 1)
#         pick_points = self.point_cloud[self.pick_num]
#         return pick_points

#     def get_model_point(self):
#         print(self.point_cloud.shape)
#         input = self.point_cloud.reshape(1, -1, 3)
#         print(input.shape)
#         print("ready to put data into model")
#         input = torch.from_numpy(input).float().cuda()
#         # output = self.model(input.transpose(2, 1))
#         output = self.model(input)

#         max_value, indices = torch.max(output, dim=1, keepdim=False)
#         print(max_value)
#         self.pick_num = indices
#         print(self.point_cloud[indices])
#         print("get point from model")
#         self.pick_num = self.pick_num.cpu().numpy()
#         print(self.pick_num, type(self.pick_num))
#         return self.point_cloud[indices]

#     def get_pc_ratio(self):
#         """
#         get ratio of point cloud that is greater than 0.95
#         """
#         input = self.point_cloud.reshape(1, -1, 3)
#         input = torch.from_numpy(input).float().cuda()
#         output = self.model(input)
#         count_greater_than_0_95 = (output > 0.95).sum().item()
#         ratio_greater_than_0_95 = count_greater_than_0_95 / output.numel()
#         return ratio_greater_than_0_95

#     def get_place_point(self, pc, pick_point):
#         """
#         get place point from place model
#         """
#         input_pick_pc = pc
#         input_pick_pc[0] = pick_point
#         input_pick_pc = torch.from_numpy(input_pick_pc).float().cuda().unsqueeze(0)
#         input_place_pc = torch.from_numpy(pc).float().cuda().unsqueeze(0)
#         output = self.place_model(
#             input_pick_pc.transpose(2, 1), input_place_pc.transpose(2, 1)
#         )
#         max_value, indices = torch.max(output, dim=1, keepdim=False)
#         print(max_value)
#         print(indices)
#         print("get place point from model")
#         return pc[indices]

#     def get_pick_point(self, pc):
#         """
#         get pick point from pick model
#         """
#         input_pc = torch.from_numpy(pc).float().cuda().unsqueeze(0)
#         output = self.pick_model(input_pc.transpose(2, 1))
#         max_value, indices = torch.max(output, dim=1, keepdim=False)
#         print(max_value)
#         print(indices)
#         print("get pick point from model")
#         return pc[indices]

#     def get_cloth_picking(self):
#         # self.semantic_data=self.data["info"]['pointSemantic']
#         self.semantic_id = self.semantic_data[self.pick_num]
#         self.seg = self.annotator_semantic.get_data()["info"]["idToLabels"]
#         # print(self.semantic_id)
#         # print(self.seg)
#         # print(self.seg.get(str(int(self.semantic_id[0]))))
#         return self.seg.get(str(int(self.semantic_id[0])))["class"]

#     def get_occlusion(self):
#         data = self.annotator_bbox.get_data()
#         semanticid = data["data"]["semanticId"]
#         occlusion_ratios = data["data"]["occlusionRatio"]
#         print(occlusion_ratios)
#         print(semanticid)

#     def get_seg_data(self):
#         # 输出彩色化的分割图（默认 False 为单通道ID图）                
        
#         self.writer = rep.WriterRegistry.get("BasicWriter")
#         self.writer.initialize(output_dir="/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask", rgb=True, semantic_segmentation=True,  colorize_semantic_segmentation=True)
#         self.writer.attach(self.render_product)
#         print("111")
#         self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}) 
#         self.annotator_semantic.attach(self.render_product)
#         # rep.orchestrator.preview()
#         # rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
#         print("222")
#         # rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
#         rep.orchestrator.run(1)

#     def write_sem_data(self):
#         # import json
#         # from PIL import Image
#         # self.writer = rep.WriterRegistry.get("BasicWriter")
#         # self.writer.initialize(output_dir="/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask", rgb=True, semantic_segmentation=True,  colorize_semantic_segmentation=True)
#         # self.writer.attach(self.render_product)
#         # print("333")
#         # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}) 
#         # self.annotator_semantic.attach(self.render_product)
#         # # rep.orchestrator.preview()
#         # # rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
#         # print("444")
#         # rep.orchestrator.step(rt_subframes=2, pause_timeline=False)

#         # sem_data = self.annotator_semantic.get_data()
#         # id_to_labels = sem_data["info"]["idToLabels"]
#         # with open("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask" + ".json", "w") as f:
#         #     json.dump(id_to_labels, f)

#         # sem_image_data = np.frombuffer(sem_data["data"], dtype=np.uint8).reshape(*sem_data["data"].shape, -1)
#         # sem_img = Image.fromarray(sem_image_data, "RGB")

#         # save_path = "/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask"
#         # sem_img.save(get_unique_filename(save_path, ".png"))

#         # save_path = "/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/rgb"
#         # rgb_data = self.camera.get_rgb()
#         # file_name = get_unique_filename(save_path, ".png")
#         # write_rgb_image(rgb_data, file_name)



#         import json
#         import numpy as np
#         from PIL import Image
#         import omni.replicator.core as rep

        
#         # Data will be captured manually using step
#         rep.orchestrator.set_capture_on_play(False)

#         # === 1. 初始化 Writer ===
#         self.writer = rep.WriterRegistry.get("BasicWriter")
#         self.writer.initialize(
#             output_dir="/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask",
#             rgb=True,
#             semantic_segmentation=True,
#             colorize_semantic_segmentation=True
#         )
#         self.writer.attach(self.render_product)
        
#         # === 2. 初始化 Annotator ===
#         self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",init_params={"colorize": True})
#         self.annotator_semantic.attach(self.render_product)
#         # for i in range(2):
#         #         self.world.step(
#         #             render=True
#         #         )
#         self.writer.detach()
#         print("semantic_data")
        
#         # # === 3. 渲染一步 ===
#         # rep.orchestrator.step(rt_subframes=2, pause_timeline=False)

#         # # === 4. 获取语义分割数据 ===
#         # sem_data = self.annotator_semantic.get_data()
#         # w, h = 512, 512   # 你创建 render_product 时指定的分辨率

#         # # 保存 idToLabels 映射
#         # id_to_labels = sem_data["info"]["idToLabels"]
#         # with open("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask.json", "w") as f:
#         #     json.dump(id_to_labels, f, indent=4)

#         # # === 5. 转换为图像 ===
#         # # 注意：sem_data["data"] 是 bytes，需要按 (H,W,4) reshape
#         # sem_image_data = np.frombuffer(sem_data["data"], dtype=np.uint8).reshape(h, w, 4)
#         # sem_img = Image.fromarray(sem_image_data[:, :, :3], "RGB")

#         # # 保存语义 mask
#         # save_path = get_unique_filename("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/mask", ".png")
#         # sem_img.save(save_path)

#         # # === 6. 保存对应的 RGB 图像 ===
#         # rgb_data = self.camera.get_rgb()   # 这里要确认 self.camera 是 rep.Camera
#         # save_path_rgb = get_unique_filename("/home/hanwenshuo/code/Garment-Pile/Data/GraspALL/mask/rgb", ".png")
#         # write_rgb_image(rgb_data, save_path_rgb)

#         # print(f"[INFO] 语义分割 mask 已保存到 {save_path}")
#         # print(f"[INFO] RGB 图像已保存到 {save_path_rgb}")



        
#         # rep.orchestrator.set_capture_on_play(False)


#     # async def capture_rgb_semantic():
#     #     # 确保捕获时模拟处于合理状态（可根据需要调整）
#     #     rep.orchestrator.set_capture_on_play(False)
        
#     #     # # 创建渲染产品（使用视口透视相机，可根据实际相机配置调整）
#     #     # render_product_path = "/OmniverseKit_Persp"
#     #     # rp = rep.create.render_product(render_product_path, (512, 512))
        
#     #     # 配置 BasicWriter，指定输出目录（这里用临时目录，可自行修改）
#     #     # output_dir = os.path.join(os.getcwd(), "capture_output")
#     #     # os.makedirs(output_dir, exist_ok=True)
        
#     #     self.writer = rep.WriterRegistry.get("BasicWriter")
#     #     self.writer.initialize(
#     #         output_dir=output_dir,
#     #         rgb=True,
#     #         semantic_segmentation=True,
#     #         colorize_semantic=True  # 可选：将语义分割图着色以便查看
#     #     )
#     #     writer.attach([self.render_product])
        
#     #     # 触发一次数据捕获
#     #     await rep.orchestrator.step_async()
        
#     #     # 等待数据写入完成
#     #     await rep.orchestrator.wait_until_complete_async()
        
#     #     # 释放资源
#     #     writer.detach()
#     #     # rp.destroy()
        
#     #     # 返回 RGB 和语义分割图像的保存路径（假设单帧捕获，可根据实际生成的文件名调整）
#     #     rgb_path = os.path.join(output_dir, "rgb_0.png")
#     #     semantic_path = os.path.join(output_dir, "semantic_0.png")
#     #     return rgb_path, semantic_path
# # class Point_Cloud_Camera:
# #     def __init__(
# #         self,
# #         camera_position,
# #         camera_orientation,
# #         frequency=20,
# #         resolution=(512, 512),
# #         prim_path="/World/point_cloud_camera",
# #         garment_num: int = 1,
# #         retrieve_model_path=None,
# #         place_model_path=None,
# #         pick_model_path=None,
# #     ):
# #         # define camera parameters
# #         self.camera_position = camera_position
# #         self.camera_orientation = camera_orientation
# #         self.frequency = frequency
# #         self.resolution = resolution
# #         self.camera_prim_path = prim_path
# #         self.camera = Camera(
# #             prim_path=self.camera_prim_path,
# #             position=self.camera_position,
# #             orientation=self.camera_orientation,
# #             frequency=self.frequency,
# #             resolution=self.resolution,
# #             )
# #         self.camera.set_world_pose(
# #             self.camera_position,
# #             self.camera_orientation,
# #             camera_axes="usd"
# #             )
# #         # self.initialize(garment_num)
# #         self.retrieve_model_path = retrieve_model_path
# #         self.place_model_path = place_model_path
# #         self.pick_model_path = pick_model_path
        
# #         # 新增：保存衣物对象引用，用于获取类别信息
# #         self.garment_wrapper = None

# #     def set_garment_wrapper(self, garment_wrapper):
# #         """设置衣物包装对象，用于获取类别信息"""
# #         self.garment_wrapper = garment_wrapper

# #     def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
# #         """
# #         add semantic objects to camera and add corresponding attribute to camera
# #         In this way, camera will generate cloud_point of semantic objects.
# #         """
# #         self.camera.set_focal_length(4.25)
# #         # define semantic objects - 为每个衣物设置语义标签，包含类别信息
# #         for i in range(garment_num):
# #             semantic_type = "class"
# #             # 如果有衣物对象，使用其类别信息作为标签
# #             if self.garment_wrapper:
# #                 category = self.garment_wrapper.get_garment_category_by_index(i)
# #                 semantic_label = f"garment_{i}_{category}"
# #                 print(f"设置衣物 {i} 的语义标签: {semantic_label}, 类别: {category}")
# #             else:
# #                 semantic_label = f"garment_{i}"
# #                 print(f"设置衣物 {i} 的语义标签: {semantic_label}")
            
# #             prim_path = f"/World/Garment/garment_{i}"
# #             rep.modify.semantics([(semantic_type, semantic_label)], prim_path)
        
# #         # add corresponding attribute to camera
# #         self.camera.initialize()
        
# #         # 注意：这里不再需要额外的segment_prim_path_list处理，
# #         # 因为我们已经在上面的循环中处理了所有衣物的语义标签
# #          # get pointcloud annotator and attach it to camera
# #         self.render_product = rep.create.render_product(self.camera_prim_path, [512, 512])
# #         self.annotator = rep.AnnotatorRegistry.get_annotator("pointcloud")
# #         self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": True}) 
# #         # self.annotator_semantic = rep.AnnotatorRegistry.get_annotator("semantic_segmentation")
# #         self.annotator_bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_3d")
# #         self.camera.add_distance_to_image_plane_to_frame()
# #         self.annotator.attach(self.render_product)
# #         self.annotator_semantic.attach(self.render_product)
# #         self.annotator_bbox.attach(self.render_product)

# #     def get_category_color_mapping(self):
# #         """定义不同衣物类别对应的颜色"""
# #         category_colors = {
# #             "Dress": [255, 0, 0],       # 红色 - 连衣裙
# #             "Tops": [0, 255, 0],        # 绿色 - 上衣
# #             "Trousers": [0, 0, 255],    # 蓝色 - 裤子
# #             "Skirt": [255, 255, 0],     # 黄色 - 裙子
# #             "Scarf_Tie": [255, 0, 255], # 紫色 - 围巾/领带
# #             "One-piece": [0, 255, 255], # 青色 - 连体衣
# #             "Hat": [255, 128, 0],       # 橙色 - 帽子
# #             "Socks": [128, 0, 255],     # 紫蓝色 - 袜子
# #             "UnderPants": [128, 128, 128], # 灰色 - 内衣
# #             "Unknown": [0, 0, 0],       # 黑色 - 未知类别
# #         }
# #         return category_colors

# #     def convert_semantic_ids_to_rgb(self, semantic_ids, info):
# #         """将32位语义ID转换为可视化的RGB图像，根据衣物类别着色"""
# #         import numpy as np
        
# #         h, w = semantic_ids.shape
# #         rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        
# #         # 获取唯一ID
# #         unique_ids = np.unique(semantic_ids)
# #         print(f"场景中发现 {len(unique_ids)} 个不同的语义ID")
        
# #         # 获取类别颜色映射
# #         category_colors = self.get_category_color_mapping()
        
# #         # 为每个唯一ID分配颜色
# #         for semantic_id in unique_ids:
# #             # 创建掩码
# #             mask = (semantic_ids == semantic_id)
# #             pixel_count = np.sum(mask)
            
# #             # 确定颜色
# #             if semantic_id == 0:  # 背景
# #                 color = [0, 0, 0]
# #                 print(f"语义ID {semantic_id} -> 背景 -> 颜色 {color} (像素数: {pixel_count})")
# #             else:
# #                 # 根据semantic_id直接获取对应的garment_index
# #                 # semantic_id通常从1开始，对应garment_index从0开始
# #                 garment_index = semantic_id - 1
                
# #                 if (self.garment_wrapper and 
# #                     0 <= garment_index < len(self.garment_wrapper.garment_categories)):
# #                     category = self.garment_wrapper.garment_categories[garment_index]
# #                     color = category_colors.get(category, category_colors["Unknown"])
# #                     print(f"语义ID {semantic_id} -> 衣物索引 {garment_index} -> 类别 {category} -> 颜色 {color} (像素数: {pixel_count})")
# #                 else:
# #                     # 如果没有类别信息或索引超出范围，使用默认颜色
# #                     default_colors = [
# #                         [255, 0, 0], [0, 255, 0], [0, 0, 255], 
# #                         [255, 255, 0], [255, 0, 255], [0, 255, 255],
# #                         [128, 128, 128], [255, 128, 0]
# #                     ]
# #                     color_idx = garment_index % len(default_colors) if garment_index >= 0 else 0
# #                     color = default_colors[color_idx]
# #                     print(f"语义ID {semantic_id} -> 未知类别 -> 颜色 {color} (像素数: {pixel_count})")
            
# #             rgb_image[mask] = color
        
# #         return rgb_image

# #     def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
# #         # print("=== 开始语义分割处理 ===")
        
# #         # 渲染一帧
# #         rep.orchestrator.step()
        
# #         # 获取语义数据
# #         semantic_data = self.annotator_semantic.get_data()
# #         semantic_ids = semantic_data["data"]
# #         info = semantic_data.get("info", {})

        
# #         # 保存图像
# #         file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
# #         rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
# #         write_rgb_image(rgb_image, file_name)
# #         print(f"成功保存到: {file_name}")

# #         file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
# #         rgb_data = self.camera.get_rgb()
# #         write_rgb_image(rgb_data, file_name)
# #         print(f"成功保存到: {file_name}")
        
# #         file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
# #         depth_data = self.camera.get_depth()
# #         imageio.imwrite(file_name, depth_data)
# #         print(f"成功保存到: {file_name}")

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
        
#         # 注意：这里不再需要额外的segment_prim_path_list处理，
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

#     def get_category_color_mapping(self):
#         """定义不同衣物类别对应的颜色"""
#         category_colors = {
#             "Glove": [255, 0, 0],       # 红色 - 连衣裙
#             "Tops": [0, 255, 0],        # 绿色 - 上衣
#             "Trousers": [0, 0, 255],    # 蓝色 - 裤子
#             "Hat": [255, 255, 0],     # 黄色 - 裙子
#             "Scarf": [255, 0, 255], # 紫色 - 围巾/领带
#             "Tie": [0, 255, 255], # 青色 - 连体衣
#             "Hat": [255, 128, 0],       # 橙色 - 帽子
#             "Socks": [128, 0, 255],     # 紫蓝色 - 袜子
#             "UnderPants": [128, 128, 128], # 灰色 - 内衣
#             "Unknown": [0, 0, 0],       # 黑色 - 未知类别
#         }
#         return category_colors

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

# #     def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
# #         # print("=== 开始语义分割处理 ===")
        
# #         # 渲染一帧
# #         rep.orchestrator.step()
        
# #         # 获取语义数据
# #         semantic_data = self.annotator_semantic.get_data()
# #         semantic_ids = semantic_data["data"]
# #         info = semantic_data.get("info", {})

        
# #         # 保存图像
# #         file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
# #         rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
# #         write_rgb_image(rgb_image, file_name)
# #         print(f"成功保存到: {file_name}")

# #         file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
# #         rgb_data = self.camera.get_rgb()
# #         write_rgb_image(rgb_data, file_name)
# #         print(f"成功保存到: {file_name}")
        
# #         file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
# #         depth_data = self.camera.get_depth()
# #         imageio.imwrite(file_name, depth_data)
# #         print(f"成功保存到: {file_name}")
#     def get_sem_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         # # 渲染一帧
#         # rep.orchestrator.step()
        
#         import json
#         # 获取语义数据
#         semantic_data = self.annotator_semantic.get_data()
#         semantic_ids = semantic_data["data"]
#         info = semantic_data.get("info", {})

#         # 生成唯一的JSON文件名
#         # 以save_path为基础文件名，使用.json扩展名
#         json_filename = self.get_unique_filename(save_path+"Json/json_"+light_intensity, extension=".json")
#         # 将info保存到JSON文件
#         with open(json_filename, 'w', encoding='utf-8') as f:
#             json.dump(info, f, ensure_ascii=False, indent=4)
#         print(f"成功保存Json文件到: {json_filename}")



#         file_name = get_unique_filename(save_path+"Label/label_"+light_intensity, ".png")
#         rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # write_rgb_image(rgb_image, file_name)
#         image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"2", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"3", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"4", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"5", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"6", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"7", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"8", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"9", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"10", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"11", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Label/label_"+"12", ".png")
#         # rgb_image = self.convert_semantic_ids_to_rgb(semantic_ids, info)
#         # # write_rgb_image(rgb_image, file_name)
#         # image = Image.fromarray(rgb_image)
#         image.save(file_name)
#         print(f"成功保存标签图像到: {file_name}")



#         # # time.sleep(1.5)
#         # # print("5秒已过去")

#         # file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
#         # rgb_data = self.camera.get_rgb()
#         # write_rgb_image(rgb_data, file_name)
#         # print(f"成功保存RGB图像到: {file_name}")

#         # # time.sleep(1.5)
#         # # print("5秒已过去")   
#         # file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
#         # depth_data = self.camera.get_depth()
#         # imageio.imwrite(file_name, depth_data)
#         # print(f"成功保存深度图像到: {file_name}")
    
#     def get_rgb_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         file_name = get_unique_filename(save_path+"RGB/rgb_"+light_intensity, ".png")
#         rgb_data = self.camera.get_rgb()
#         # write_rgb_image(rgb_data, file_name)
#         image = Image.fromarray(rgb_data)
#         image.save(file_name)
#         print(f"成功保存RGB图像到: {file_name}")

    
#     def get_depth_graph(self, save_path="data/rgb/rgb", count=None, light_intensity="1"):
#         file_name = get_unique_filename(save_path+"Depth/depth_"+light_intensity, ".png")
#         depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"2", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"3", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"4", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"5", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"6", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"7", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"8", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"9", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"10", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"11", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")

#         file_name = get_unique_filename(save_path+"Depth/depth_"+"12", ".png")
#         # depth_data = self.camera.get_depth()
#         # image = Image.fromarray(depth_data)
#         # image.save(file_name)
#         imageio.imwrite(file_name, depth_data)
#         print(f"成功保存深度图像到: {file_name}")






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
import time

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
        # 新增：保存semantic_id到garment_index的映射
        self.semantic_id_to_garment_index = {}

   

    def initialize(self, garment_num:int, segment_pc_enable:bool=True, segment_prim_path_list=None):
        """
        add semantic objects to camera and add corresponding attribute to camera
        In this way, camera will generate cloud_point of semantic objects.
        """
        self.camera.set_focal_length(4.25)
        # garment_num = 8
        # self.garment_wrapper = ["Glove", "Hat", "Scarf", "Socks", "Tie", "Top", "Trousers", "UnderPants", "Glove", "Hat"]
        # # define semantic objects - 为每个衣物设置语义标签，包含类别信息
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

    # def get_category_color_mapping(self):
    #     """定义不同衣物类别对应的颜色"""
    #     category_colors = {
    #         "Dress": [255, 0, 0],       # 红色 - 连衣裙
    #         "Tops": [0, 255, 0],        # 绿色 - 上衣
    #         "Trousers": [0, 0, 255],    # 蓝色 - 裤子
    #         "Skirt": [255, 255, 0],     # 黄色 - 裙子
    #         "Scarf_Tie": [255, 0, 255], # 紫色 - 围巾/领带
    #         "One-piece": [0, 255, 255], # 青色 - 连体衣
    #         "Hat": [255, 128, 0],       # 橙色 - 帽子
    #         "Socks": [128, 0, 255],     # 紫蓝色 - 袜子
    #         "UnderPants": [128, 128, 128], # 灰色 - 内衣
    #         "Unknown": [0, 0, 0],       # 黑色 - 未知类别
    #     }
    #     return category_colors

    # def convert_semantic_ids_to_rgb(self, semantic_ids):
    #     """将32位语义ID转换为可视化的RGB图像，直接使用解码的RGB颜色"""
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
    #             # 解码32位RGBA语义ID，只使用RGB部分
    #             b = semantic_id & 0xFF
    #             g = (semantic_id >> 8) & 0xFF  
    #             r = (semantic_id >> 16) & 0xFF
    #             # a = (semantic_id >> 24) & 0xFF  # Alpha通道不使用
                
    #             color = [r, g, b]
    #             print(f"语义ID {semantic_id} -> 解码RGB({r}, {g}, {b}) (像素数: {pixel_count})")
            
    #         # 将颜色应用到掩码区域
    #         rgb_image[mask] = color
        
    #     return rgb_image

    # def decode_argb_to_rgba(self, argb_value):
    #     """
    #     将ARGB格式的32位整数解码为RGBA四元组
        
    #     参数:
    #         argb_value: ARGB格式的32位无符号整数
    #     返回:
    #         (R, G, B, A)四元组，每个分量范围0-255
    #     """
    #     # 确保输入是32位无符号整数（处理可能的符号问题）
    #     argb_value = argb_value & 0xFFFFFFFF
        
    #     # 提取各个通道的值
    #     alpha = (argb_value >> 24) & 0xFF  # 最高8位是Alpha
    #     red = (argb_value >> 16) & 0xFF    # 次高8位是Red
    #     green = (argb_value >> 8) & 0xFF   # 中间8位是Green
    #     blue = argb_value & 0xFF           # 最低8位是Blue
        
    #     return (red, green, blue, alpha)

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

