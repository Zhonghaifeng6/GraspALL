<h2 align="center">
  <b><tt>GraspALL</tt>: <br>
  Adaptive Structural Compensation from Illumination Variation for Robotic Garment Grasping in Any Low-Light Conditions</b>
</h2>

<div align="center">
<b>CVPR 2026 Highlight </b>
</div>

<br>

<div align="center">
    <a href="https://arxiv.org/abs/2603.14789" target="_blank">
    <img src="https://img.shields.io/badge/Paper-arXiv-green" alt="Paper arXiv"></a>
    <a href="https://github.com/Zhonghaifeng6/GraspALL" target="_blank">
    <img src="https://img.shields.io/badge/Code-Github-blue" alt="Github Code"/></a>
    <a href="https://github.com/Zhonghaifeng6/GraspALL/releases/download/v1.0-video/GraspALL_Video.mp4" target="_blank">
    <img src="https://img.shields.io/badge/Video-Download-orange" alt="Video Download"/></a>
</div>

<br>

<p align="center">
  <img src="./Repo_Image/GraspALL_Overview.png" alt="GraspALL Overview" width="90%" />
</p>

<p align="center">
<b>The grasping performance of GraspALL in the living room (left) and bedroom (right) scenes under different illumination
conditions.</b>
</p>

<p align="center">
  <img src="./Repo_Image/GraspALL_Model.png" alt="GraspALL Model" width="90%" />
</p>

<p align="center">
<b>Overview of GraspALL model</b>
</p>

## TODO

- [x] Release the model code, <a href="https://drive.google.com/file/d/1sPdWhs7uebueDkEJOJXiukG5mDlS0zTD/view?usp=drive_link" target="_blank">checkpoints</a> and <a href="https://drive.google.com/file/d/1sPdWhs7uebueDkEJOJXiukG5mDlS0zTD/view?usp=drive_link" target="_blank">MIGG dataset</a>.
- [ ] Release simulation <a href="https://huggingface.co/datasets/Hwsss/GraspALL-Asset" target="_blank">assets</a> and evaluation environment.

## Acknowledgement

The Isaac Sim simulation environment in GraspALL is adapted from [Garment-Pile](https://github.com/AlwaySleepy/Garment-Pile). We gratefully acknowledge the authors for releasing their simulation framework and assets, which served as an important foundation for constructing the GraspALL simulation scenes.

## Citation

If you find this project useful, please consider citing GraspALL:

```bibtex
@inproceedings{Zhong_2026_CVPR_GraspALL,
  title={GraspALL: Adaptive Structural Compensation from Illumination Variation for Robotic Garment Grasping in Any Low-Light Conditions},
  author={Zhong, Haifeng and Han, Wenshuo and Wang, Zhouyu and Feng, Runyang and Tang, Fan and Lee, Tong-Yee and Fan, Zipei and Wu, Ruihai and Wang, Yuran and Dong, Hao and Chen, Hechang and Chang, Hyung Jin and Gao, Yixing},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

## Isaac Sim 4.5.0 data collection

See the [Bed and Sofa collection guide](Data_Collection/README.md) for setup and batch capture.
