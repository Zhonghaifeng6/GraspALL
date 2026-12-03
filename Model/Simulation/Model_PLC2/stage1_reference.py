import logging
import os
import sys
from tqdm import tqdm
import os.path as osp

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, random_split, Dataset, Subset
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:
        def __init__(self, *args, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass
import torch.nn.functional as F
import numpy as np
from PIL import Image

from utils.dataset import LowLightDataset
from config import UNetConfig
try:
    from loss import SSIM
except Exception:
    SSIM = None
from model_one import Stage1Model,UNetFull


criterion_L1 = nn.L1Loss()
criterion_L2 = nn.MSELoss()
ssim_loss = SSIM(window_size=11) if SSIM is not None else None
cfg = UNetConfig()


class BrightnessLoss(nn.Module):
    """
    亮度损失函数：计算预测图像与真值图像的平均亮度差异
    公式：|Y_pred - Y_gt|
    其中 Y = 0.2126R + 0.7152G + 0.0722B
    """
    def __init__(self):
        super(BrightnessLoss, self).__init__()

    def forward(self, pred, gt):
        """
        pred, gt: Tensor, shape [B, 3, H, W]，值范围 [0, 1]
        返回：标量损失（可反向传播）
        """
        # 根据亮度公式计算每张图的平均亮度
        pred_L = 0.2126 * pred[:, 0, :, :] + 0.7152 * pred[:, 1, :, :] + 0.0722 * pred[:, 2, :, :]
        gt_L   = 0.2126 * gt[:, 0, :, :]   + 0.7152 * gt[:, 1, :, :]   + 0.0722 * gt[:, 2, :, :]

        # 计算每张图片的平均亮度
        pred_mean = pred_L.mean(dim=[1, 2])
        gt_mean = gt_L.mean(dim=[1, 2])

        # 亮度差的绝对值（可微分）
        loss = torch.abs(pred_mean - gt_mean).mean()
        return loss

criterion_brightness = BrightnessLoss()


def calculate_psnr(preds, labels, max_pixel=1.0):
    """
    计算 PSNR
    preds: numpy array, 预测图像，范围[0,1]
    labels: numpy array, 真实图像，范围[0,1]
    max_pixel: 图像像素最大值，默认为1.0，如果是0-255范围则设为255
    """
    mse = np.mean((preds.astype(np.float32) - labels.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


def inference_and_evaluate(net, device):
    test_dataset = TestDataset(getattr(cfg, 'test_dark_dir', './dat3/test/dark'),
                               getattr(cfg, 'test_image_dir', './dat3/test/image'))
    if len(test_dataset) == 0:
        return 0.0
    if getattr(cfg, 'max_eval_samples', 0):
        test_dataset = Subset(test_dataset, range(min(len(test_dataset), cfg.max_eval_samples)))
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    net.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            dark = batch['dark'].to(device=device, dtype=torch.float32)
            normal = batch['normal'].to(device=device, dtype=torch.float32)

            preds, _ = net(dark)

            # ✅ 将 tensor 转为 CPU numpy
            preds_np = preds.detach().cpu().numpy()
            normal_np = normal.detach().cpu().numpy()

            all_preds.append(preds_np)
            all_labels.append(normal_np)

    # ✅ 现在列表里全是 numpy 数组，可以安全转换
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    psnr = calculate_psnr(all_preds, all_labels)
    return psnr


# ----------------- 推理用数据集 -----------------
class TestDataset(Dataset):
    def __init__(self, dark_dir, normal_dir, scale=1):
        self.dark_dir = dark_dir
        self.normal_dir = normal_dir
        self.scale = scale

        # 只取 rgb_ 开头的文件
        self.img_names = [f for f in os.listdir(dark_dir) if f.startswith('rgb_')]
        logging.info(f'Creating test dataset with {len(self.img_names)} examples')

    def __len__(self):
        return len(self.img_names)

    @classmethod
    def preprocess(cls, pil_img, is_mask=False):
        newW, newH = cfg.size, cfg.size
        pil_img = pil_img.resize((newW, newH))
        img_nd = np.array(pil_img, dtype=np.float32)

        if is_mask:
            img_nd = np.expand_dims(img_nd, axis=2)
        else:
            img_nd = img_nd / 255.0
            if len(img_nd.shape) == 2:
                img_nd = np.expand_dims(img_nd, axis=2)

        img_trans = img_nd.transpose((2, 0, 1))
        return img_trans.astype(np.float32)

    def __getitem__(self, i):
        dark_name = self.img_names[i]        # e.g. rgb_1_0.png
        suffix = dark_name.split('_', 1)[1]  # e.g. 1_0.png

        dark_path = osp.join(self.dark_dir, f'rgb_{suffix}')
        normal_path = osp.join(self.normal_dir, f'rgb_{suffix}')

        dark = Image.open(dark_path)
        normal = Image.open(normal_path)

        dark = self.preprocess(dark)
        normal = self.preprocess(normal)

        return {
            'dark': torch.from_numpy(dark),
            'normal': torch.from_numpy(normal)
        }


def train_net(net: Stage1Model, cfg, device):

    # dataset expects keys 'image' (normal) and 'dark' (low-light)
    dataset = LowLightDataset(cfg.image_dir, cfg.mask_dir, cfg.dark_dir, cfg.depth_dir, cfg.scale)
    if getattr(cfg, 'max_train_samples', 0):
        dataset = Subset(dataset, range(min(len(dataset), cfg.max_train_samples)))

    val_percent = cfg.validation / 100.0
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds,
                              batch_size=cfg.batch_size,
                              shuffle=True,
                              num_workers=0,
                              pin_memory=True)

    writer = SummaryWriter(comment=f'Stage1_LR_{cfg.lr}_BS_{cfg.batch_size}_SCALE_{cfg.scale}')
    global_step = 0

    logging.info(f'''Starting Stage-1 training:
        Epochs:          {cfg.epochs}
        Batch size:      {cfg.batch_size}
        Learning rate:   {cfg.lr}
        Optimizer:       {cfg.optimizer}
        Training size:   {n_train}
        Validation size: {n_val}
        Device:          {device}
        Images scaling:  {cfg.scale}
    ''')

    # 优化器：不要把 codebook 的 buffer/非参数部分传入 optimizer（默认 model.parameters() 只包含 parameter）
    if cfg.optimizer == 'Adam':
        optimizer = optim.Adam(net.parameters(), lr=cfg.lr , weight_decay=cfg.weight_decay)
    elif cfg.optimizer == 'RMSprop':
        optimizer = optim.RMSprop(net.parameters(), lr=cfg.lr, weight_decay=getattr(cfg, 'weight_decay', 0))
    else:
        optimizer = optim.SGD(net.parameters(), lr=cfg.lr, momentum=getattr(cfg, 'momentum', 0.9),
                              weight_decay=getattr(cfg, 'weight_decay', 0), nesterov=getattr(cfg, 'nesterov', False))

    scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                               milestones=getattr(cfg, 'lr_decay_milestones', [30, 60]),
                                               gamma=getattr(cfg, 'lr_decay_gamma', 0.1))


    best_psnr = 1.0  # 用 PSNR 保存最佳模型

    for epoch in range(cfg.epochs):

        net.train()
        epoch_loss = 0.0

        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{cfg.epochs}', unit='img') as pbar:
            for batch in train_loader:
                imgs = batch['image'].to(device=device, dtype=torch.float32)   # normal
                dark = batch['dark'].to(device=device, dtype=torch.float32)   # low-light

                # forward: Stage1Model.forward 返回 output(增强结果), aux
                output, aux = net(dark)

                # 从 aux 里拿最后特征和亮度索引
                last_feat = aux['last_feat_map']  # (B, C, H, W)
                curve_idx = aux['curve_idx']  # (B,)

                # 1) 重建损失
                loss_l1 = criterion_L1(output, imgs)
                loss_l2 = criterion_L2(output, imgs)

                # loss_ssim = ssim_loss(output, imgs)

                loss_bright = criterion_brightness(output, imgs)

                # 2）亮度谱库损失
                loss_codebook = net.codebook.codebook_loss(last_feat, curve_idx)

                # 总损失
                loss_total = loss_l1  + loss_l2 + loss_codebook * 0.1 +  loss_bright

                optimizer.zero_grad()
                loss_total.backward()
                optimizer.step()

                # 更新 codebook（EMA）：不参与梯度计算
                with torch.no_grad():
                    net.write_codebook_from_aux(curve_idx, last_feat)

                epoch_loss += loss_total.item()
                writer.add_scalar('Loss/train_step', loss_total.item(), global_step)
                writer.add_scalar('Loss/train_l1', loss_l1.item(), global_step)
                writer.add_scalar('Loss/train_l2', loss_l2.item(), global_step)
                writer.add_scalar('Loss/train_code', loss_codebook.item(), global_step)
                writer.add_scalar('model/lr', optimizer.param_groups[0]['lr'], global_step)

                pbar.set_postfix({"loss": loss_total.item()})
                pbar.update(imgs.shape[0])
                global_step += 1

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        logging.info(f'[Stage-1][Epoch {epoch+1}] avg_train_loss={avg_train_loss:.6f}')

        # ----------------- 使用测试集推理并计算 PSNR -----------------
        psnr = inference_and_evaluate(net, device=device)
        logging.info(f'[Stage-1][Epoch {epoch + 1}] mid_L1={psnr:.4f}')
        writer.add_scalar('PSNR/test', psnr, epoch + 1)

        os.makedirs(cfg.checkpoints_dir_s1, exist_ok=True)
        epoch_dir = os.path.join(cfg.checkpoints_dir_s1, f'epoch_{epoch+1:03d}')
        net.save_state(epoch_dir)
        torch.save(net.state_dict(), os.path.join(epoch_dir, 'stage1_model_weights.pt'))
        logging.info(f'[Stage-1] Epoch checkpoint saved to {epoch_dir}')

        # 如果 PSNR 提升，则保存最佳权重
        if psnr > best_psnr:
            best_psnr = psnr
            os.makedirs(cfg.checkpoints_dir_s1, exist_ok=True)
            best_path = os.path.join(cfg.checkpoints_dir_s1, 'best_stage1.pth')
            torch.save(net.state_dict(), best_path)
            net.save_state(cfg.checkpoints_dir_s1)
            logging.info(f'[Stage-1] New best model (PSNR={psnr:.4f}) saved to {best_path}')

        # 更新学习率
        scheduler.step()

    writer.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # 初始化 Stage-1 模型，优先从 cfg 中读取超参（若 cfg 没包含则使用默认）
    net = Stage1Model(
        num_curves=getattr(cfg, 'num_curves', 12),
        curve_resolution=getattr(cfg, 'curve_resolution', 256),
        curve_max_scale=getattr(cfg, 'curve_max_scale', 2.0),
        codebook_slots=getattr(cfg, 'codebook_slots', 12),
        encoder_base_ch=getattr(cfg, 'encoder_base_ch', 64),
        encoder_levels=getattr(cfg, 'encoder_levels', 4),
        ema_momentum=getattr(cfg, 'ema_momentum', 0.99),
        device=device
    )
    net.to(device=device)

    try:
        train_net(net=net, cfg=cfg, device=device)
    except KeyboardInterrupt:
        logging.info('KeyboardInterrupt — saving current model state as INTERRUPTED_stage1.pth')
        torch.save(net.state_dict(), 'INTERRUPTED_stage1.pth')
        net.save_state('./INTERRUPTED_stage1_artifacts')
        sys.exit(0)
