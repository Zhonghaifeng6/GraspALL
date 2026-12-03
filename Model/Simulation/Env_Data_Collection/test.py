import sys

sys.path.append("Env_Config/")
import numpy as np
import torch
from termcolor import cprint
import imageio
from Model.pointnet2_Retrieve_Model import Retrieve_Model as Aff_Model
from Model.pointnet2_Place_Model import Place_Model
from Model.pointnet2_Pick_Model import Pick_Model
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
import omni.replicator.core as rep
import random

