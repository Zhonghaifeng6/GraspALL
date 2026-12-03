## 豆包更新4 选统一颜色的最大连续区域（去噪）→ 计算该区域的最大内接正方形中心
import cv2
import numpy as np
from typing import Dict, Tuple, Optional
import os

def generate_gaussian_heatmap(shape, center, sigma=30):
    h, w = shape
    x = np.arange(0, w)
    y = np.arange(0, h)
    xx, yy = np.meshgrid(x, y)
    heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
    heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
    return heatmap

def get_unique_filename(file_path: str) -> str:
    """
    生成唯一的文件路径，如果文件已存在则在后缀前添加递增数字（从0开始）
    Args:
        file_path: 原始文件路径（包含后缀）
    Returns:
        唯一的文件路径
    """
    if not os.path.exists(file_path):
        return file_path
    
    dir_name = os.path.dirname(file_path)
    file_name = os.path.basename(file_path)
    name_without_ext, ext = os.path.splitext(file_name)
    
    counter = 0
    while True:
        new_file_name = f"{name_without_ext}_{counter}{ext}"
        new_file_path = os.path.join(dir_name, new_file_name)
        if not os.path.exists(new_file_path):
            return new_file_path
        counter += 1

def parse_semantic_info(info):
    """从 info 中解析语义类别到颜色的映射"""
    COLORS = {}
    id_to_labels = info.get('idToLabels', {})
    print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
    for color_str, label_info in id_to_labels.items():
        class_name = label_info.get('class', '').lower()
        if class_name in ['background', 'unlabelled']:
            print(f" 跳过: {class_name}")
            continue
        try:
            color_values = color_str.strip("()").split(",")
            r, g, b, a = [int(c.strip()) for c in color_values]
            COLORS[class_name] = (r, g, b)
            print(f" 解析类别 '{class_name}': RGB({r}, {g}, {b})")
        except (ValueError, IndexError) as e:
            print(f" 解析颜色失败: {color_str}, error: {e}")
            continue
    return COLORS

def get_largest_continuous_region(mask, color, min_area=500):
    """
    从mask中获取指定颜色的最大连续区域（去噪）
    Args:
        mask: 语义分割mask (H, W, 3)
        color: 目标颜色 (R, G, B)
        min_area: 最小区域面积（过滤噪声）
    Returns:
        largest_region: 最大连续区域的二值掩码
        max_area: 最大区域面积
    """
    # 1. 提取指定颜色的原始掩码
    color_array = np.array(color, dtype=mask.dtype)
    raw_mask = np.all(mask == color_array, axis=-1).astype(np.uint8) * 255
    
    # 2. 形态学去噪（先腐蚀再膨胀，去除小噪声点）
    kernel_small = np.ones((3, 3), np.uint8)
    kernel_medium = np.ones((5, 5), np.uint8)
    # 腐蚀：收缩小区域（噪声）
    eroded = cv2.erode(raw_mask, kernel_small, iterations=1)
    # 膨胀：恢复目标区域形状
    denoised_mask = cv2.dilate(eroded, kernel_medium, iterations=1)
    
    # 3. 查找所有连续区域（轮廓）
    contours, _ = cv2.findContours(denoised_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    
    # 4. 筛选面积大于min_area的区域，找到最大的
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
    if not valid_contours:
        return None, 0
    
    max_contour = max(valid_contours, key=cv2.contourArea)
    max_area = cv2.contourArea(max_contour)
    
    # 5. 生成最大区域的二值掩码
    largest_region = np.zeros_like(raw_mask)
    cv2.drawContours(largest_region, [max_contour], -1, 255, -1)
    
    return largest_region.astype(bool), max_area

def get_max_inscribed_square_center(region_mask):
    """
    计算连续区域的最大内接正方形的中心
    Args:
        region_mask: 连续区域的二值掩码 (H, W)
    Returns:
        (center_x, center_y): 最大内接正方形的中心坐标
        square_info: 正方形信息（x, y, side_length）
    """
    # 1. 获取区域的最小包围矩形
    y_coords, x_coords = np.where(region_mask)
    if len(x_coords) == 0 or len(y_coords) == 0:
        raise ValueError("区域掩码无有效像素")
    
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    width = x_max - x_min + 1
    height = y_max - y_min + 1
    
    # 2. 最大内接正方形的边长 = 包围矩形的最小边长
    side_length = min(width, height)
    # 3. 正方形的左上角坐标（居中放置）
    square_x = x_min + (width - side_length) // 2
    square_y = y_min + (height - side_length) // 2
    # 4. 正方形的中心坐标
    center_x = square_x + side_length // 2
    center_y = square_y + side_length // 2
    
    square_info = (square_x, square_y, side_length)
    return (center_x, center_y), square_info

def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None, min_region_area=500):
    """从图像中获取抓取点
    Args:
        rgb: RGB 图像 (H, W, 3)
        depth: 深度图像 (H, W)
        mask: 语义分割 mask (H, W, 3) RGB 格式
        info: 包含语义信息的字典
        affordance_map_path: 可选，保存结果的路径
        visualize: 是否可视化结果
        sigma: 高斯热力图的标准差（默认30）
        output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
        min_region_area: 最小连续区域面积（过滤噪声，默认500）
    Returns:
        (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
    Raises:
        ValueError: 当语义分割失败或无有效区域时抛出
    """
    if output_path is not None and affordance_map_path is None:
        affordance_map_path = output_path
    
    # 1. 解析类别颜色映射
    COLORS = parse_semantic_info(info)
    if not COLORS:
        error_msg = "SEMANTIC_FAILURE: 未能从 info 中解析出任何可用类别（所有衣物被标记为UNLABELLED）"
        print(f"\n{'='*70}")
        print(f"错误: {error_msg}")
        print(f"{'='*70}\n")
        raise ValueError(error_msg)
    
    print(f"解析到的类别颜色映射: {COLORS}")
    
    # 2. 检查mask格式
    if len(mask.shape) != 3 or mask.shape[2] != 3:
        raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
    # 3. 遍历所有类别，找到每个类别的最大连续区域，再选全局最大的
    global_largest_region = None
    global_max_area = 0
    target_class = None
    target_color = None
    
    for class_name, color in COLORS.items():
        print(f"\n处理类别 '{class_name}' (RGB{color})...")
        # 获取该类别的最大连续区域（去噪）
        region_mask, region_area = get_largest_continuous_region(mask, color, min_area=min_region_area)
        if region_mask is not None and region_area > 0:
            print(f"  类别 '{class_name}' 的最大连续区域面积: {region_area} 像素")
            # 更新全局最大区域
            if region_area > global_max_area:
                global_max_area = region_area
                global_largest_region = region_mask
                target_class = class_name
                target_color = color
        else:
            print(f"  类别 '{class_name}' 无有效连续区域（已过滤噪声）")
    
    if global_largest_region is None:
        raise ValueError("所有类别均无有效连续区域（可能被噪声过滤或无实际物体）")
    
    print(f"\n全局最大连续区域：类别 '{target_class}'，面积: {global_max_area} 像素")
    
    # 4. 计算最大连续区域的最大内接正方形中心（核心抓取点）
    (x_2d, y_2d), square_info = get_max_inscribed_square_center(global_largest_region)
    square_x, square_y, square_side = square_info
    print(f"最大内接正方形：位置({square_x}, {square_y})，边长: {square_side} 像素")
    print(f"抓取点（正方形中心）: ({x_2d}, {y_2d})")
    
    # 5. 深度值处理（优先中心深度，无效则用区域平均）
    depth_value = depth[y_2d, x_2d]
    if depth_value <= 0:
        print(f"警告：抓取点 ({x_2d}, {y_2d}) 深度无效（{depth_value}），使用区域平均深度")
        valid_depth_mask = global_largest_region & (depth > 0)
        if np.any(valid_depth_mask):
            depth_value = np.mean(depth[valid_depth_mask])
        else:
            raise ValueError(f"目标区域 '{target_class}' 内没有有效深度值")
    
    print(f"最终抓取点: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
    # 6. 精简可视化（仅保留核心元素）
    if visualize or affordance_map_path:
        vis_image = rgb.copy()
        
        # 绘制最大连续区域轮廓（绿色）
        contours, _ = cv2.findContours(global_largest_region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
        # 绘制最大内接正方形（蓝色虚线）
        cv2.rectangle(vis_image, (square_x, square_y), 
                      (square_x + square_side, square_y + square_side), 
                      (255, 0, 0), 2, cv2.LINE_AA)
        
        # 绘制抓取点（红色实心圆+黄色边框+十字准星）
        cv2.circle(vis_image, (x_2d, y_2d), 10, (0, 0, 255), -1)
        cv2.circle(vis_image, (x_2d, y_2d), 15, (255, 255, 0), 2)
        
        cross_size = 20
        cv2.line(vis_image, (x_2d - cross_size, y_2d), (x_2d + cross_size, y_2d), (255, 255, 0), 2)
        cv2.line(vis_image, (x_2d, y_2d - cross_size), (x_2d, y_2d + cross_size), (255, 255, 0), 2)
        
        # 添加关键文本
        cv2.putText(vis_image, f"Target: {target_class}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        grasp_text = f"Grasp: ({x_2d}, {y_2d}), Depth: {depth_value:.4f}"
        cv2.putText(vis_image, grasp_text, (x_2d + 20, y_2d - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        if affordance_map_path:
            # 保存可视化结果
            vis_save_path = affordance_map_path.replace('.png', 'grasp_vis.png')
            unique_vis_path = get_unique_filename(vis_save_path)
            cv2.imwrite(unique_vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
            print(f"可视化结果已保存到: {unique_vis_path}")
            
            # 可选保存高斯热力图
            if sigma is not None:
                gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (x_2d, y_2d), sigma=sigma)
                gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
                gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
                gaussian_save_path = affordance_map_path.replace('.png', 'gaussian.png')
                unique_gaussian_path = get_unique_filename(gaussian_save_path)
                cv2.imwrite(unique_gaussian_path, gaussian_overlay)
                print(f"高斯热力图已保存到: {unique_gaussian_path}")
        
        if visualize:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
            # 子图1：RGB图+所有标注
            axes[0].imshow(vis_image)
            axes[0].set_title('Grasp Point Result')
            axes[0].axis('off')
            
            # 子图2：最大连续区域掩码
            mask_vis = np.zeros_like(rgb)
            mask_vis[global_largest_region] = rgb[global_largest_region]
            axes[1].imshow(mask_vis)
            axes[1].set_title(f'Largest Region: {target_class}')
            axes[1].axis('off')
            
            plt.tight_layout()
            plt.show()
    
    return x_2d, y_2d, float(depth_value)

# ### 豆包更新3，计算几何中心点而不是外接矩形中心点
# import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional
# import os

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap

# def get_unique_filename(file_path: str) -> str:
#     """
#     生成唯一的文件路径，如果文件已存在则在后缀前添加递增数字（从0开始）
#     Args:
#         file_path: 原始文件路径（包含后缀）
#     Returns:
#         唯一的文件路径
#     """
#     if not os.path.exists(file_path):
#         return file_path
    
#     # 分离路径、文件名和后缀
#     dir_name = os.path.dirname(file_path)
#     file_name = os.path.basename(file_path)
#     name_without_ext, ext = os.path.splitext(file_name)
    
#     # 查找最大的现有编号
#     counter = 0
#     while True:
#         new_file_name = f"{name_without_ext}_{counter}{ext}"
#         new_file_path = os.path.join(dir_name, new_file_name)
#         if not os.path.exists(new_file_path):
#             return new_file_path
#         counter += 1

# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f" 跳过: {class_name}")
#             continue
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f" 解析类别 '{class_name}': RGB({r}, {g}, {b})")
#         except (ValueError, IndexError) as e:
#             print(f" 解析颜色失败: {color_str}, error: {e}")
#             continue
#     return COLORS

# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None):
#     """从图像中获取抓取点
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选，保存结果的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差（默认30）
#         output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     Raises:
#         ValueError: 当语义分割失败时抛出，包含特定错误码
#     """
#     # 如果传入了 output_path 但没有 affordance_map_path，使用 output_path
#     if output_path is not None and affordance_map_path is None:
#         affordance_map_path = output_path
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
#     if not COLORS:
#         # 保留特定错误标记
#         error_msg = "SEMANTIC_FAILURE: 未能从 info 中解析出任何可用类别（所有衣物被标记为UNLABELLED）"
#         print(f"\n{'='*70}")
#         print(f"错误: {error_msg}")
#         print(f"{'='*70}\n")
#         raise ValueError(error_msg)
    
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素（核心：找出面积最大的物体）
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数和对应的二值mask
#     class_pixels = {}
#     class_masks = {}
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)  # 该类别的二值掩码
#         pixel_count = np.sum(match)
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#         print(f" 类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 选择面积最大的物体作为目标抓取物体
#     max_area_class = max(class_pixels, key=class_pixels.get)
#     max_area_mask = class_masks[max_area_class]
#     max_area_pixels = class_pixels[max_area_class]
#     print(f"面积最大的物体: '{max_area_class}'，像素数: {max_area_pixels}")
    
#     # 4. 核心优化：计算目标物体掩码区域的几何中心点（所有像素坐标的平均值）
#     y_coords, x_coords = np.where(max_area_mask)  # 获取所有目标像素的坐标
#     if len(x_coords) == 0 or len(y_coords) == 0:
#         raise ValueError(f"目标物体 '{max_area_class}' 的掩码区域无有效像素")
    
#     # 计算坐标平均值（四舍五入为整数像素坐标）
#     x_2d = int(np.round(np.mean(x_coords)))
#     y_2d = int(np.round(np.mean(y_coords)))
#     print(f"目标物体几何中心点（所有像素坐标平均值）: ({x_2d}, {y_2d})")
    
#     # 5. 深度值处理（保留原优化逻辑）
#     depth_value = depth[y_2d, x_2d]
#     if depth_value <= 0:
#         print(f"警告：抓取点 ({x_2d}, {y_2d}) 深度无效（{depth_value}），使用目标区域平均深度")
#         valid_depth_mask = max_area_mask & (depth > 0)
#         if np.any(valid_depth_mask):
#             depth_value = np.mean(depth[valid_depth_mask])
#         else:
#             raise ValueError(f"目标物体 '{max_area_class}' 区域内没有有效深度值")
    
#     print(f"最终抓取点: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
#     # 6. 可视化优化（仅保留核心相关，删除无关元素）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制目标物体轮廓（绿色，明确抓取对象）
#         contours, _ = cv2.findContours(max_area_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制几何中心点（红色实心圆+黄色边框+十字准星，突出核心抓取点）
#         cv2.circle(vis_image, (x_2d, y_2d), 10, (0, 0, 255), -1)  # 红色实心圆（核心点）
#         cv2.circle(vis_image, (x_2d, y_2d), 15, (255, 255, 0), 2)  # 黄色边框（增强辨识度）
        
#         # 十字准星（进一步突出抓取点）
#         cross_size = 20
#         cv2.line(vis_image, (x_2d - cross_size, y_2d), (x_2d + cross_size, y_2d), (255, 255, 0), 2)
#         cv2.line(vis_image, (x_2d, y_2d - cross_size), (x_2d, y_2d + cross_size), (255, 255, 0), 2)
        
#         # 添加关键文本信息（简洁明了）
#         cv2.putText(vis_image, f"Target: {max_area_class}", (20, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)  # 目标类别
#         grasp_text = f"Grasp: ({x_2d}, {y_2d}), Depth: {depth_value:.4f}"
#         cv2.putText(vis_image, grasp_text, (x_2d + 20, y_2d - 20),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)  # 抓取点信息
        
#         if affordance_map_path:
#             # 生成唯一路径，避免文件覆盖
#             # 1. 保存核心可视化结果（RGB图+标注）
#             vis_save_path = affordance_map_path.replace('.png', 'grasp_vis.png')
#             unique_vis_path = get_unique_filename(vis_save_path)
#             cv2.imwrite(unique_vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
#             print(f"可视化结果已保存到: {unique_vis_path}")
            
#             # 2. 可选：保留高斯热力图功能（基于抓取点）
#             if sigma is not None:
#                 gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (x_2d, y_2d), sigma=sigma)
#                 gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
#                 gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
#                 gaussian_save_path = affordance_map_path.replace('.png', 'gaussian.png')
#                 unique_gaussian_path = get_unique_filename(gaussian_save_path)
#                 cv2.imwrite(unique_gaussian_path, gaussian_overlay)
#                 print(f"高斯热力图已保存到: {unique_gaussian_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
#             fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
#             # 子图1：RGB图+所有标注（核心结果展示）
#             axes[0].imshow(vis_image)
#             axes[0].set_title('Grasp Point Result')
#             axes[0].axis('off')
            
#             # 子图2：目标物体单独掩码（辅助确认目标区域）
#             mask_vis = np.zeros_like(rgb)
#             mask_vis[max_area_mask] = rgb[max_area_mask]  # 仅显示目标物体的RGB信息
#             axes[1].imshow(mask_vis)
#             axes[1].set_title(f'Target Object: {max_area_class}')
#             axes[1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return x_2d, y_2d, float(depth_value)

# ### 豆包更新2
# import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional
# import os

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap

# def get_unique_filename(file_path: str) -> str:
#     """
#     生成唯一的文件路径，如果文件已存在则在后缀前添加递增数字（从0开始）
#     Args:
#         file_path: 原始文件路径（包含后缀）
#     Returns:
#         唯一的文件路径
#     """
#     if not os.path.exists(file_path):
#         return file_path
    
#     # 分离路径、文件名和后缀
#     dir_name = os.path.dirname(file_path)
#     file_name = os.path.basename(file_path)
#     name_without_ext, ext = os.path.splitext(file_name)
    
#     # 查找最大的现有编号
#     counter = 0
#     while True:
#         new_file_name = f"{name_without_ext}_{counter}{ext}"
#         new_file_path = os.path.join(dir_name, new_file_name)
#         if not os.path.exists(new_file_path):
#             return new_file_path
#         counter += 1

# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f" 跳过: {class_name}")
#             continue
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f" 解析类别 '{class_name}': RGB({r}, {g}, {b})")
#         except (ValueError, IndexError) as e:
#             print(f" 解析颜色失败: {color_str}, error: {e}")
#             continue
#     return COLORS

# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None):
#     """从图像中获取抓取点
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选，保存结果的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差（默认30）
#         output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     """
#     # 如果传入了 output_path 但没有 affordance_map_path，使用 output_path
#     if output_path is not None and affordance_map_path is None:
#         affordance_map_path = output_path
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
#     if not COLORS:
#         raise ValueError("未能从 info 中解析出任何可用类别")
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素（核心：找出面积最大的物体）
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数和对应的二值mask
#     class_pixels = {}
#     class_masks = {}
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         pixel_count = np.sum(match)
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#         print(f" 类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 选择面积最大的物体作为目标抓取物体
#     max_area_class = max(class_pixels, key=class_pixels.get)
#     max_area_mask = class_masks[max_area_class]
#     max_area_pixels = class_pixels[max_area_class]
#     print(f"面积最大的物体: '{max_area_class}'，像素数: {max_area_pixels}")
    
#     # 4. 计算目标物体的最小包围矩形及其中心点（直接作为抓取点）
#     # 找到物体的轮廓
#     contours, _ = cv2.findContours(max_area_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours:
#         raise ValueError(f"未能找到 '{max_area_class}' 的轮廓")
    
#     # 计算所有轮廓的最小包围矩形（合并所有轮廓的边界）
#     all_points = np.vstack([contour.reshape(-1, 2) for contour in contours])
#     x_min, y_min = np.min(all_points, axis=0)
#     x_max, y_max = np.max(all_points, axis=0)
    
#     # 最小包围矩形的中心点（直接作为抓取点）
#     x_2d = int((x_min + x_max) / 2)
#     y_2d = int((y_min + y_max) / 2)
    
#     # 获取抓取点的深度值（若该点深度无效，取目标区域内的平均深度）
#     depth_value = depth[y_2d, x_2d]
#     if depth_value <= 0:
#         print(f"警告：抓取点 ({x_2d}, {y_2d}) 深度无效，使用目标区域平均深度")
#         valid_depth_mask = max_area_mask & (depth > 0)
#         if np.any(valid_depth_mask):
#             depth_value = np.mean(depth[valid_depth_mask])
#         else:
#             raise ValueError(f"目标物体 '{max_area_class}' 区域内没有有效深度值")
    
#     print(f"目标物体最小包围矩形：x[{x_min:.0f}, {x_max:.0f}], y[{y_min:.0f}, {y_max:.0f}]")
#     print(f"最终抓取点（矩形中心点）: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
#     # 5. 可视化（仅保留与核心逻辑相关的内容）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制目标物体轮廓（绿色）
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制最小包围矩形（黄色）
#         cv2.rectangle(vis_image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 255), 2)
        
#         # 绘制抓取点（红色实心圆+黄色边框+十字准星）
#         cv2.circle(vis_image, (x_2d, y_2d), 10, (0, 0, 255), -1)
#         cv2.circle(vis_image, (x_2d, y_2d), 15, (255, 255, 0), 2)
        
#         cross_size = 20
#         cv2.line(vis_image, (x_2d - cross_size, y_2d), (x_2d + cross_size, y_2d), (255, 255, 0), 2)
#         cv2.line(vis_image, (x_2d, y_2d - cross_size), (x_2d, y_2d + cross_size), (255, 255, 0), 2)
        
#         # 添加文本信息
#         text = f"Grasp: ({x_2d}, {y_2d}), Depth: {depth_value:.4f}"
#         cv2.putText(vis_image, text, (x_2d + 20, y_2d - 20),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
#         cv2.putText(vis_image, f"Target: {max_area_class}", (20, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
#         if affordance_map_path:
#             # 生成唯一的保存路径
#             # 1. 保存核心可视化结果
#             vis_save_path = affordance_map_path.replace('.png', 'grasp_vis.png')
#             unique_vis_path = get_unique_filename(vis_save_path)
#             cv2.imwrite(unique_vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
#             print(f"可视化结果已保存到: {unique_vis_path}")
            
#             # 2. 可选：保存高斯热力图（基于抓取点）
#             if sigma is not None:
#                 gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (x_2d, y_2d), sigma=sigma)
#                 gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
#                 gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
#                 gaussian_save_path = affordance_map_path.replace('.png', 'gaussian.png')
#                 unique_gaussian_path = get_unique_filename(gaussian_save_path)
#                 cv2.imwrite(unique_gaussian_path, gaussian_overlay)
#                 print(f"高斯热力图已保存到: {unique_gaussian_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
#             fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
#             # 显示RGB图+所有标注（目标轮廓、包围框、抓取点）
#             axes[0].imshow(vis_image)
#             axes[0].set_title('Grasp Point Result')
#             axes[0].axis('off')
            
#             # 显示目标物体单独mask
#             mask_vis = np.zeros_like(rgb)
#             mask_vis[max_area_mask] = rgb[max_area_mask]  # 只显示目标物体
#             axes[1].imshow(mask_vis)
#             axes[1].set_title(f'Target Object: {max_area_class}')
#             axes[1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return x_2d, y_2d, float(depth_value)

### 豆包更新1 我修改了抓取点选择逻辑，核心改为「选面积最大物体→找其最小包围矩形中心→选 k 个最近深度点→挑离中心最近的点」，同时保留相关可视化、删除无关部分
# import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional
# import os

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap

# def get_unique_filename(file_path: str) -> str:
#     """
#     生成唯一的文件路径，如果文件已存在则在后缀前添加递增数字（从0开始）
#     Args:
#         file_path: 原始文件路径（包含后缀）
#     Returns:
#         唯一的文件路径
#     """
#     if not os.path.exists(file_path):
#         return file_path
    
#     # 分离路径、文件名和后缀
#     dir_name = os.path.dirname(file_path)
#     file_name = os.path.basename(file_path)
#     name_without_ext, ext = os.path.splitext(file_name)
    
#     # 查找最大的现有编号
#     counter = 0
#     while True:
#         new_file_name = f"{name_without_ext}_{counter}{ext}"
#         new_file_path = os.path.join(dir_name, new_file_name)
#         if not os.path.exists(new_file_path):
#             return new_file_path
#         counter += 1

# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f" 跳过: {class_name}")
#             continue
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f" 解析类别 '{class_name}': RGB({r}, {g}, {b})")
#         except (ValueError, IndexError) as e:
#             print(f" 解析颜色失败: {color_str}, error: {e}")
#             continue
#     return COLORS

# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None, k=20):
#     """从图像中获取抓取点
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选，保存结果的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差（默认30）
#         output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
#         k: 选择离相机最近的点的数量（默认5）
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     """
#     # 如果传入了 output_path 但没有 affordance_map_path，使用 output_path
#     if output_path is not None and affordance_map_path is None:
#         affordance_map_path = output_path
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
#     if not COLORS:
#         raise ValueError("未能从 info 中解析出任何可用类别")
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素（重点：找出面积最大的物体）
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数和对应的二值mask
#     class_pixels = {}
#     class_masks = {}
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         pixel_count = np.sum(match)
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#         print(f" 类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 选择面积最大的物体作为目标抓取物体
#     max_area_class = max(class_pixels, key=class_pixels.get)
#     max_area_mask = class_masks[max_area_class]
#     max_area_pixels = class_pixels[max_area_class]
#     print(f"面积最大的物体: '{max_area_class}'，像素数: {max_area_pixels}")
    
#     # 4. 计算目标物体的最小包围矩形及其中心点
#     # 找到物体的轮廓
#     contours, _ = cv2.findContours(max_area_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours:
#         raise ValueError(f"未能找到 '{max_area_class}' 的轮廓")
    
#     # 计算所有轮廓的最小包围矩形（合并所有轮廓的边界）
#     all_points = np.vstack([contour.reshape(-1, 2) for contour in contours])
#     x_min, y_min = np.min(all_points, axis=0)
#     x_max, y_max = np.max(all_points, axis=0)
    
#     # 最小包围矩形的中心点（目标中心）
#     target_center_x = (x_min + x_max) / 2
#     target_center_y = (y_min + y_max) / 2
#     print(f"目标物体最小包围矩形：x[{x_min:.0f}, {x_max:.0f}], y[{y_min:.0f}, {y_max:.0f}]")
#     print(f"目标物体中心点：({target_center_x:.0f}, {target_center_y:.0f})")
    
#     # 5. 在目标物体区域中筛选有效深度点（深度>0）
#     valid_depth_mask = max_area_mask & (depth > 0)
#     if not np.any(valid_depth_mask):
#         raise ValueError(f"目标物体 '{max_area_class}' 区域内没有有效深度值")
    
#     # 获取有效深度点的坐标和深度值
#     valid_y, valid_x = np.where(valid_depth_mask)
#     valid_depths = depth[valid_y, valid_x]
#     print(f"目标物体区域内有效深度点数量: {len(valid_depths)}")
    
#     # 6. 选择k个离相机最近的点（深度值最小）
#     # 按深度升序排序，取前k个（若有效点不足k个，则取全部）
#     k = min(k, len(valid_depths))
#     sorted_indices = np.argsort(valid_depths)[:k]
#     candidate_x = valid_x[sorted_indices]
#     candidate_y = valid_y[sorted_indices]
#     candidate_depths = valid_depths[sorted_indices]
    
#     print(f"筛选出的{k}个最近点：")
#     for i, (x, y, d) in enumerate(zip(candidate_x, candidate_y, candidate_depths)):
#         print(f"  候选点{i+1}: ({x}, {y}), 深度: {d:.4f}")
    
#     # 7. 计算候选点到目标中心点的距离，选择最近的点作为抓取点
#     distances = np.sqrt((candidate_x - target_center_x)**2 + (candidate_y - target_center_y)**2)
#     best_idx = np.argmin(distances)
#     x_2d = candidate_x[best_idx]
#     y_2d = candidate_y[best_idx]
#     depth_value = candidate_depths[best_idx]
    
#     print(f"最佳抓取点（离目标中心最近的候选点）: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
#     print(f"到目标中心点的距离: {distances[best_idx]:.2f} 像素")
    
#     # 8. 可视化（仅保留与新策略相关的内容）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制目标物体轮廓（绿色）
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制最小包围矩形（黄色）
#         cv2.rectangle(vis_image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 255), 2)
        
#         # 绘制目标中心点（红色实心圆）
#         cv2.circle(vis_image, (int(target_center_x), int(target_center_y)), 8, (0, 0, 255), -1)
#         cv2.putText(vis_image, "Center", (int(target_center_x) + 10, int(target_center_y) - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
#         # 绘制k个候选点（蓝色空心圆）
#         for x, y in zip(candidate_x, candidate_y):
#             cv2.circle(vis_image, (int(x), int(y)), 6, (255, 0, 0), 2)
        
#         # 绘制最佳抓取点（红色实心圆+黄色边框）
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 10, (0, 0, 255), -1)
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 15, (255, 255, 0), 2)
        
#         # 绘制十字准星
#         cross_size = 20
#         cv2.line(vis_image, (int(x_2d) - cross_size, int(y_2d)), (int(x_2d) + cross_size, int(y_2d)), (255, 255, 0), 2)
#         cv2.line(vis_image, (int(x_2d), int(y_2d) - cross_size), (int(x_2d), int(y_2d) + cross_size), (255, 255, 0), 2)
        
#         # 添加文本信息
#         text = f"Grasp: ({x_2d}, {y_2d}), Depth: {depth_value:.4f}"
#         cv2.putText(vis_image, text, (int(x_2d) + 20, int(y_2d) - 20),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
#         if affordance_map_path:
#             # 生成唯一的保存路径
#             # 1. 保存可视化结果（核心结果图）
#             vis_save_path = affordance_map_path.replace('.png', 'grasp_vis.png')
#             unique_vis_path = get_unique_filename(vis_save_path)
#             cv2.imwrite(unique_vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
#             print(f"可视化结果已保存到: {unique_vis_path}")
            
#             # 2. 保存高斯热力图（可选，基于最佳抓取点）
#             if sigma is not None:
#                 gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (int(x_2d), int(y_2d)), sigma=sigma)
#                 gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
#                 gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
#                 gaussian_save_path = affordance_map_path.replace('.png', 'gaussian.png')
#                 unique_gaussian_path = get_unique_filename(gaussian_save_path)
#                 cv2.imwrite(unique_gaussian_path, gaussian_overlay)
#                 print(f"高斯热力图已保存到: {unique_gaussian_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
#             fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
#             # 显示RGB图+所有标注（目标轮廓、包围框、中心点、候选点、抓取点）
#             axes[0].imshow(vis_image)
#             axes[0].set_title('Grasp Point Selection Result')
#             axes[0].axis('off')
            
#             # 显示目标物体mask（突出目标区域）
#             mask_vis = np.zeros_like(rgb)
#             mask_vis[max_area_mask] = rgb[max_area_mask]  # 只显示目标物体的RGB
#             axes[1].imshow(mask_vis)
#             axes[1].set_title(f'Target Object: {max_area_class}')
#             axes[1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return int(x_2d), int(y_2d), float(depth_value)

### 选点不好的版本（海锋师兄提供的）
# import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional
# import os

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap

# def get_unique_filename(file_path: str) -> str:
#     """
#     生成唯一的文件路径，如果文件已存在则在后缀前添加递增数字（从0开始）
#     Args:
#         file_path: 原始文件路径（包含后缀）
#     Returns:
#         唯一的文件路径
#     """
#     if not os.path.exists(file_path):
#         return file_path
    
#     # 分离路径、文件名和后缀
#     dir_name = os.path.dirname(file_path)
#     file_name = os.path.basename(file_path)
#     name_without_ext, ext = os.path.splitext(file_name)
    
#     # 查找最大的现有编号
#     counter = 0
#     while True:
#         new_file_name = f"{name_without_ext}_{counter}{ext}"
#         new_file_path = os.path.join(dir_name, new_file_name)
#         if not os.path.exists(new_file_path):
#             return new_file_path
#         counter += 1

# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f" 跳过: {class_name}")
#             continue
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f" 解析类别 '{class_name}': RGB({r}, {g}, {b})")
#         except (ValueError, IndexError) as e:
#             print(f" 解析颜色失败: {color_str}, error: {e}")
#             continue
#     return COLORS

# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None):
#     """从图像中获取抓取点
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选，保存 affordance map 的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差（默认30）
#         output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     """
#     # 如果传入了 output_path 但没有 affordance_map_path，使用 output_path
#     if output_path is not None and affordance_map_path is None:
#         affordance_map_path = output_path
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
#     if not COLORS:
#         raise ValueError("未能从 info 中解析出任何可用类别")
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数
#     class_pixels = {}
#     class_masks = {}
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         pixel_count = np.sum(match)
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#         print(f" 类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 创建可抓取区域的二值 mask
#     graspable_mask = np.zeros(mask.shape[:2], dtype=bool)
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         graspable_mask |= match
    
#     if not np.any(graspable_mask):
#         raise ValueError("未找到任何可抓取像素")
#     print(f"可抓取像素总数: {np.sum(graspable_mask)}")
    
#     # 4. 创建 affordance map（可抓取性分数图）
#     # 基于深度信息和距离中心的距离
#     affordance_map = np.zeros(mask.shape[:2], dtype=np.float32)
    
#     # 只在可抓取区域计算 affordance
#     if np.any(graspable_mask):
#         # 获取可抓取区域的深度
#         valid_depth_mask = graspable_mask & (depth > 0)
#         if np.any(valid_depth_mask):
#             # 深度归一化（越近越好）
#             valid_depths = depth[valid_depth_mask]
#             min_depth = np.min(valid_depths)
#             max_depth = np.max(valid_depths)
            
#             if max_depth > min_depth:
#                 # 深度分数：近的点分数高
#                 depth_score = np.zeros_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0 - (depth[valid_depth_mask] - min_depth) / (max_depth - min_depth)
#             else:
#                 depth_score = np.ones_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0
            
#             # 距离中心的分数（中心区域分数高）
#             h, w = mask.shape[:2]
#             y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
#             center_y, center_x = h // 2, w // 2
            
#             # 计算到中心的归一化距离
#             max_dist = np.sqrt((h/2)**2 + (w/2)**2)
#             dist_to_center = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
#             center_score = 1.0 - (dist_to_center / max_dist)
            
#             # 综合分数
#             affordance_map = depth_score * 0.1 + center_score * 0.9
#             affordance_map[~graspable_mask] = 0
#         else:
#             print("警告: 可抓取区域没有有效深度值")
#             affordance_map[graspable_mask] = 1.0
    
#     # 5. 应用形态学操作，去除小的噪点
#     kernel = np.ones((5, 5), np.uint8)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask_cleaned, cv2.MORPH_CLOSE, kernel)
#     affordance_map[graspable_mask_cleaned == 0] = 0
    
#     # 6. 选择最佳抓取点
#     if np.max(affordance_map) == 0:
#         # 如果没有 affordance 分数，从可抓取区域随机选择
#         print("警告: affordance map 全为0，随机选择抓取点")
#         valid_points = np.where(graspable_mask)
#         if len(valid_points[0]) == 0:
#             raise ValueError("没有有效的抓取点")
#         idx = np.random.randint(len(valid_points[0]))
#         y_2d = valid_points[0][idx]
#         x_2d = valid_points[1][idx]
#     else:
#         # 选择 affordance 最高的点
#         y_2d, x_2d = np.unravel_index(np.argmax(affordance_map), affordance_map.shape)
    
#     # 获取深度值
#     depth_value = depth[y_2d, x_2d]
#     print(f"选择的抓取点: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
#     # 7. 可视化（可选）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制可抓取区域边界
#         contours, _ = cv2.findContours(graspable_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制抓取点
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 10, (255, 0, 0), -1)
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 15, (255, 255, 0), 2)
        
#         # 绘制十字准星
#         cross_size = 20
#         cv2.line(vis_image, (int(x_2d) - cross_size, int(y_2d)), (int(x_2d) + cross_size, int(y_2d)), (255, 255, 0), 2)
#         cv2.line(vis_image, (int(x_2d), int(y_2d) - cross_size), (int(x_2d), int(y_2d) + cross_size), (255, 255, 0), 2)
        
#         # 添加文本信息
#         cv2.putText(vis_image, f"Grasp: ({x_2d}, {y_2d})", (int(x_2d) + 20, int(y_2d) - 20), 
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
#         if affordance_map_path:
#             # 生成唯一的保存路径
#             # 1. 保存可视化结果
#             vis_save_path = affordance_map_path.replace('.png', 'grasp_vis.png')
#             unique_vis_path = get_unique_filename(vis_save_path)
#             cv2.imwrite(unique_vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
#             print(f"可视化结果已保存到: {unique_vis_path}")
            
#             # 2. 保存 affordance map（热力图）
#             affordance_normalized = (affordance_map * 255).astype(np.uint8)
#             affordance_colored = cv2.applyColorMap(affordance_normalized, cv2.COLORMAP_JET)
#             affordance_save_path = affordance_map_path.replace('.png', 'affordance.png')
#             unique_affordance_path = get_unique_filename(affordance_save_path)
#             cv2.imwrite(unique_affordance_path, affordance_colored)
#             print(f"Affordance map 已保存到: {unique_affordance_path}")
            
#             # 3. 可选：保存高斯热力图（使用 sigma 参数）
#             if sigma is not None:
#                 gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (int(x_2d), int(y_2d)), sigma=sigma)
#                 gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
#                 gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
#                 gaussian_save_path = affordance_map_path.replace('.png', 'gaussian.png')
#                 unique_gaussian_path = get_unique_filename(gaussian_save_path)
#                 cv2.imwrite(unique_gaussian_path, gaussian_overlay)
#                 print(f"高斯热力图已保存到: {unique_gaussian_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
#             fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
#             axes[0, 0].imshow(rgb)
#             axes[0, 0].set_title('RGB Image')
#             axes[0, 0].axis('off')
            
#             axes[0, 1].imshow(mask)
#             axes[0, 1].set_title('Semantic Mask')
#             axes[0, 1].axis('off')
            
#             axes[1, 0].imshow(affordance_map, cmap='jet')
#             axes[1, 0].set_title('Affordance Map')
#             axes[1, 0].axis('off')
            
#             axes[1, 1].imshow(vis_image)
#             axes[1, 1].set_title('Grasp Point')
#             axes[1, 1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return int(x_2d), int(y_2d), float(depth_value)

# import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap


# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
    
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
    
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
    
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
        
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f"  跳过: {class_name}")
#             continue
        
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
            
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f"  解析类别 '{class_name}': RGB({r}, {g}, {b})")
            
#         except (ValueError, IndexError) as e:
#             print(f"  解析颜色失败: {color_str}, error: {e}")
#             continue
    
#     return COLORS


# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30, output_path=None):
#     """从图像中获取抓取点
    
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选，保存 affordance map 的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差（默认30）
#         output_path: 可选，输出路径的别名（与 affordance_map_path 相同）
    
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     """
    
#     # 如果传入了 output_path 但没有 affordance_map_path，使用 output_path
#     if output_path is not None and affordance_map_path is None:
#         affordance_map_path = output_path
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
    
#     if not COLORS:
#         raise ValueError("未能从 info 中解析出任何可用类别")
    
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数
#     class_pixels = {}
#     class_masks = {}
    
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         pixel_count = np.sum(match)
        
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#             print(f"  类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
    
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 创建可抓取区域的二值 mask
#     graspable_mask = np.zeros(mask.shape[:2], dtype=bool)
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         graspable_mask |= match
    
#     if not np.any(graspable_mask):
#         raise ValueError("未找到任何可抓取像素")
    
#     print(f"可抓取像素总数: {np.sum(graspable_mask)}")
    
#     # 4. 创建 affordance map（可抓取性分数图）
#     # 基于深度信息和距离中心的距离
#     affordance_map = np.zeros(mask.shape[:2], dtype=np.float32)
    
#     # 只在可抓取区域计算 affordance
#     if np.any(graspable_mask):
#         # 获取可抓取区域的深度
#         valid_depth_mask = graspable_mask & (depth > 0)
        
#         if np.any(valid_depth_mask):
#             # 深度归一化（越近越好）
#             valid_depths = depth[valid_depth_mask]
#             min_depth = np.min(valid_depths)
#             max_depth = np.max(valid_depths)
            
#             if max_depth > min_depth:
#                 # 深度分数：近的点分数高
#                 depth_score = np.zeros_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0 - (depth[valid_depth_mask] - min_depth) / (max_depth - min_depth)
#             else:
#                 depth_score = np.ones_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0
            
#             # 距离中心的分数（中心区域分数高）
#             h, w = mask.shape[:2]
#             y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
#             center_y, center_x = h // 2, w // 2
            
#             # 计算到中心的归一化距离
#             max_dist = np.sqrt((h/2)**2 + (w/2)**2)
#             dist_to_center = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
#             center_score = 1.0 - (dist_to_center / max_dist)
            
#             # 综合分数
#             affordance_map = depth_score * 0.1 + center_score * 0.9
#             affordance_map[~graspable_mask] = 0
#         else:
#             print("警告: 可抓取区域没有有效深度值")
#             affordance_map[graspable_mask] = 1.0
    
#     # 5. 应用形态学操作，去除小的噪点
#     kernel = np.ones((5, 5), np.uint8)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask_cleaned, cv2.MORPH_CLOSE, kernel)
#     affordance_map[graspable_mask_cleaned == 0] = 0
    
#     # 6. 选择最佳抓取点
#     if np.max(affordance_map) == 0:
#         # 如果没有 affordance 分数，从可抓取区域随机选择
#         print("警告: affordance map 全为0，随机选择抓取点")
#         valid_points = np.where(graspable_mask)
#         if len(valid_points[0]) == 0:
#             raise ValueError("没有有效的抓取点")
        
#         idx = np.random.randint(len(valid_points[0]))
#         y_2d = valid_points[0][idx]
#         x_2d = valid_points[1][idx]
#     else:
#         # 选择 affordance 最高的点
#         y_2d, x_2d = np.unravel_index(np.argmax(affordance_map), affordance_map.shape)
    
#     # 获取深度值
#     depth_value = depth[y_2d, x_2d]
    
#     print(f"选择的抓取点: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
#     # 7. 可视化（可选）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制可抓取区域边界
#         contours, _ = cv2.findContours(graspable_mask.astype(np.uint8), 
#                                        cv2.RETR_EXTERNAL, 
#                                        cv2.CHAIN_APPROX_SIMPLE)
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制抓取点
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 10, (255, 0, 0), -1)
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 15, (255, 255, 0), 2)
        
#         # 绘制十字准星
#         cross_size = 20
#         cv2.line(vis_image, 
#                 (int(x_2d) - cross_size, int(y_2d)), 
#                 (int(x_2d) + cross_size, int(y_2d)), 
#                 (255, 255, 0), 2)
#         cv2.line(vis_image, 
#                 (int(x_2d), int(y_2d) - cross_size), 
#                 (int(x_2d), int(y_2d) + cross_size), 
#                 (255, 255, 0), 2)
        
#         # 添加文本信息
#         cv2.putText(vis_image, 
#                    f"Grasp: ({x_2d}, {y_2d})", 
#                    (int(x_2d) + 20, int(y_2d) - 20),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
#         if affordance_map_path:
#             # 保存可视化结果
#             cv2.imwrite(affordance_map_path.replace('.png', '_grasp_vis.png'), 
#                        cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
            
#             # 保存 affordance map（热力图）
#             affordance_normalized = (affordance_map * 255).astype(np.uint8)
#             affordance_colored = cv2.applyColorMap(affordance_normalized, cv2.COLORMAP_JET)
#             cv2.imwrite(affordance_map_path.replace('.png', '_affordance.png'), 
#                        affordance_colored)
            
#             # 可选：保存高斯热力图（使用 sigma 参数）
#             if sigma is not None:
#                 gaussian_heatmap = generate_gaussian_heatmap(mask.shape[:2], (int(x_2d), int(y_2d)), sigma=sigma)
#                 gaussian_colored = cv2.applyColorMap(gaussian_heatmap, cv2.COLORMAP_JET)
#                 gaussian_overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.7, gaussian_colored, 0.5, 0)
#                 cv2.imwrite(affordance_map_path.replace('.png', '_gaussian.png'), 
#                            gaussian_overlay)
            
#             print(f"可视化结果已保存到: {affordance_map_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
            
#             fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
#             axes[0, 0].imshow(rgb)
#             axes[0, 0].set_title('RGB Image')
#             axes[0, 0].axis('off')
            
#             axes[0, 1].imshow(mask)
#             axes[0, 1].set_title('Semantic Mask')
#             axes[0, 1].axis('off')
            
#             axes[1, 0].imshow(affordance_map, cmap='jet')
#             axes[1, 0].set_title('Affordance Map')
#             axes[1, 0].axis('off')
            
#             axes[1, 1].imshow(vis_image)
#             axes[1, 1].set_title('Grasp Point')
#             axes[1, 1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return int(x_2d), int(y_2d), float(depth_value)

    # import cv2
# import numpy as np
# from typing import Dict, Tuple, Optional

# def generate_gaussian_heatmap(shape, center, sigma=30):
#     h, w = shape
#     x = np.arange(0, w)
#     y = np.arange(0, h)
#     xx, yy = np.meshgrid(x, y)
#     heatmap = np.exp(-((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / (2 * sigma ** 2))
#     heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
#     return heatmap


# def parse_semantic_info(info):
#     """从 info 中解析语义类别到颜色的映射"""
#     COLORS = {}
    
#     # 获取 idToLabels
#     id_to_labels = info.get('idToLabels', {})
    
#     print(f"解析 idToLabels, 共 {len(id_to_labels)} 个条目")
    
#     for color_str, label_info in id_to_labels.items():
#         class_name = label_info.get('class', '').lower()
        
#         # 跳过背景和未标记类别
#         if class_name in ['background', 'unlabelled']:
#             print(f"  跳过: {class_name}")
#             continue
        
#         # 解析颜色字符串 "(R, G, B, A)"
#         try:
#             color_values = color_str.strip("()").split(",")
#             r, g, b, a = [int(c.strip()) for c in color_values]
            
#             # 使用类名作为键，颜色作为值
#             COLORS[class_name] = (r, g, b)
#             print(f"  解析类别 '{class_name}': RGB({r}, {g}, {b})")
            
#         except (ValueError, IndexError) as e:
#             print(f"  解析颜色失败: {color_str}, error: {e}")
#             continue
    
#     return COLORS


# def get_grasp_point_from_images(rgb, depth, mask, info, affordance_map_path=None, visualize=False, sigma=30):
#     """从图像中获取抓取点
    
#     Args:
#         rgb: RGB 图像 (H, W, 3)
#         depth: 深度图像 (H, W)
#         mask: 语义分割 mask (H, W, 3) RGB 格式
#         info: 包含语义信息的字典
#         affordance_map_path: 可选,保存 affordance map 的路径
#         visualize: 是否可视化结果
#         sigma: 高斯热力图的标准差(如果需要使用)
    
#     Returns:
#         (x_2d, y_2d, depth_value): 抓取点的 2D 坐标和深度值
#     """
    
#     # 1. 解析类别颜色映射（类名 -> RGB）
#     COLORS = parse_semantic_info(info)
    
#     if not COLORS:
#         raise ValueError("未能从 info 中解析出任何可用类别")
    
#     print(f"解析到的类别颜色映射: {COLORS}")
    
#     # 2. 检查 mask 格式并统计像素
#     if len(mask.shape) != 3 or mask.shape[2] != 3:
#         raise ValueError(f"Mask 格式不正确，期望 (H, W, 3)，实际: {mask.shape}")
    
#     # 统计每个类别的像素数
#     class_pixels = {}
#     class_masks = {}
    
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         pixel_count = np.sum(match)
        
#         if pixel_count > 0:
#             class_pixels[class_name] = pixel_count
#             class_masks[class_name] = match
#             print(f"  类别 '{class_name}' (RGB{color}): {pixel_count} 像素")
    
#     print(f"各类别像素统计: {class_pixels}")
    
#     if not class_pixels:
#         # 检查是否所有像素都是黑色（背景）
#         black_pixels = np.sum(np.all(mask == [0, 0, 0], axis=-1))
#         total_pixels = mask.shape[0] * mask.shape[1]
#         print(f"黑色/背景像素: {black_pixels}/{total_pixels}")
#         raise ValueError("未在 mask 中找到任何已定义类别。")
    
#     # 3. 创建可抓取区域的二值 mask
#     graspable_mask = np.zeros(mask.shape[:2], dtype=bool)
#     for class_name, color in COLORS.items():
#         color_array = np.array(color, dtype=mask.dtype)
#         match = np.all(mask == color_array, axis=-1)
#         graspable_mask |= match
    
#     if not np.any(graspable_mask):
#         raise ValueError("未找到任何可抓取像素")
    
#     print(f"可抓取像素总数: {np.sum(graspable_mask)}")
    
#     # 4. 创建 affordance map（可抓取性分数图）
#     # 基于深度信息和距离中心的距离
#     affordance_map = np.zeros(mask.shape[:2], dtype=np.float32)
    
#     # 只在可抓取区域计算 affordance
#     if np.any(graspable_mask):
#         # 获取可抓取区域的深度
#         valid_depth_mask = graspable_mask & (depth > 0)
        
#         if np.any(valid_depth_mask):
#             # 深度归一化（越近越好）
#             valid_depths = depth[valid_depth_mask]
#             min_depth = np.min(valid_depths)
#             max_depth = np.max(valid_depths)
            
#             if max_depth > min_depth:
#                 # 深度分数：近的点分数高
#                 depth_score = np.zeros_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0 - (depth[valid_depth_mask] - min_depth) / (max_depth - min_depth)
#             else:
#                 depth_score = np.ones_like(depth, dtype=np.float32)
#                 depth_score[valid_depth_mask] = 1.0
            
#             # 距离中心的分数（中心区域分数高）
#             h, w = mask.shape[:2]
#             y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
#             center_y, center_x = h // 2, w // 2
            
#             # 计算到中心的归一化距离
#             max_dist = np.sqrt((h/2)**2 + (w/2)**2)
#             dist_to_center = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
#             center_score = 1.0 - (dist_to_center / max_dist)
            
#             # 综合分数
#             affordance_map = depth_score * 0.6 + center_score * 0.4
#             affordance_map[~graspable_mask] = 0
#         else:
#             print("警告: 可抓取区域没有有效深度值")
#             affordance_map[graspable_mask] = 1.0
    
#     # 5. 应用形态学操作，去除小的噪点
#     kernel = np.ones((5, 5), np.uint8)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
#     graspable_mask_cleaned = cv2.morphologyEx(graspable_mask_cleaned, cv2.MORPH_CLOSE, kernel)
#     affordance_map[graspable_mask_cleaned == 0] = 0
    
#     # 6. 选择最佳抓取点
#     if np.max(affordance_map) == 0:
#         # 如果没有 affordance 分数，从可抓取区域随机选择
#         print("警告: affordance map 全为0，随机选择抓取点")
#         valid_points = np.where(graspable_mask)
#         if len(valid_points[0]) == 0:
#             raise ValueError("没有有效的抓取点")
        
#         idx = np.random.randint(len(valid_points[0]))
#         y_2d = valid_points[0][idx]
#         x_2d = valid_points[1][idx]
#     else:
#         # 选择 affordance 最高的点
#         y_2d, x_2d = np.unravel_index(np.argmax(affordance_map), affordance_map.shape)
    
#     # 获取深度值
#     depth_value = depth[y_2d, x_2d]
    
#     print(f"选择的抓取点: ({x_2d}, {y_2d}), 深度: {depth_value:.4f}")
    
#     # 7. 可视化（可选）
#     if visualize or affordance_map_path:
#         vis_image = rgb.copy()
        
#         # 绘制可抓取区域边界
#         contours, _ = cv2.findContours(graspable_mask.astype(np.uint8), 
#                                        cv2.RETR_EXTERNAL, 
#                                        cv2.CHAIN_APPROX_SIMPLE)
#         cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
#         # 绘制抓取点
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 10, (255, 0, 0), -1)
#         cv2.circle(vis_image, (int(x_2d), int(y_2d)), 15, (255, 255, 0), 2)
        
#         # 绘制十字准星
#         cross_size = 20
#         cv2.line(vis_image, 
#                 (int(x_2d) - cross_size, int(y_2d)), 
#                 (int(x_2d) + cross_size, int(y_2d)), 
#                 (255, 255, 0), 2)
#         cv2.line(vis_image, 
#                 (int(x_2d), int(y_2d) - cross_size), 
#                 (int(x_2d), int(y_2d) + cross_size), 
#                 (255, 255, 0), 2)
        
#         # 添加文本信息
#         cv2.putText(vis_image, 
#                    f"Grasp: ({x_2d}, {y_2d})", 
#                    (int(x_2d) + 20, int(y_2d) - 20),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
#         if affordance_map_path:
#             # 保存可视化结果
#             cv2.imwrite(affordance_map_path.replace('.png', '_grasp_vis.png'), 
#                        cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
            
#             # 保存 affordance map（热力图）
#             affordance_normalized = (affordance_map * 255).astype(np.uint8)
#             affordance_colored = cv2.applyColorMap(affordance_normalized, cv2.COLORMAP_JET)
#             cv2.imwrite(affordance_map_path.replace('.png', '_affordance.png'), 
#                        affordance_colored)
            
#             print(f"可视化结果已保存到: {affordance_map_path}")
        
#         if visualize:
#             import matplotlib.pyplot as plt
            
#             fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
#             axes[0, 0].imshow(rgb)
#             axes[0, 0].set_title('RGB Image')
#             axes[0, 0].axis('off')
            
#             axes[0, 1].imshow(mask)
#             axes[0, 1].set_title('Semantic Mask')
#             axes[0, 1].axis('off')
            
#             axes[1, 0].imshow(affordance_map, cmap='jet')
#             axes[1, 0].set_title('Affordance Map')
#             axes[1, 0].axis('off')
            
#             axes[1, 1].imshow(vis_image)
#             axes[1, 1].set_title('Grasp Point')
#             axes[1, 1].axis('off')
            
#             plt.tight_layout()
#             plt.show()
    
#     return int(x_2d), int(y_2d), float(depth_value)