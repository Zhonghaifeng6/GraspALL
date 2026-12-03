import logging
import os
import sys
import os.path as osp
from tqdm import tqdm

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

from losses import LovaszLossSoftmax
from utils.dataset import BasicDataset
from config import UNetConfig
from model_three import Stage3Model
from model_one import BrightnessCurveBank, FeatureMapCodebook
from model_one import FeatureMapCodebook as StructureProtoCodebook  # Stage2 codebook




class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # inputs: [B, C, H, W] (logits)
        # targets: [B, H, W] or [B,1,H,W]
        if targets.dim() == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)  # [B,H,W]

        num_classes = inputs.shape[1]
        inputs = F.softmax(inputs, dim=1)   # 转概率

        # one-hot targets
        targets_onehot = F.one_hot(targets, num_classes=num_classes)  # [B,H,W,C]
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()  # [B,C,H,W]

        # flatten
        inputs = inputs.contiguous().view(inputs.shape[0], num_classes, -1)
        targets_onehot = targets_onehot.contiguous().view(targets_onehot.shape[0], num_classes, -1)

        intersection = (inputs * targets_onehot).sum(dim=2)
        dice = (2. * intersection + self.smooth) / (inputs.sum(dim=2) + targets_onehot.sum(dim=2) + self.smooth)
        loss = 1 - dice.mean()
        return loss


# ---------------------------
#  Loss helpers
# ---------------------------
def l1_loss(a, b):
    return torch.mean(torch.abs(a - b))

def gradient_x(img):
    # img: B,C,H,W
    return img[..., :, :, 1:] - img[..., :, :, :-1]

def gradient_y(img):
    return img[..., :, 1:, :] - img[..., :, :-1, :]

def edge_aware_smoothness(I: torch.Tensor, img: torch.Tensor, alpha=10.0):
    """
    边缘感知光照平滑：鼓励 I 在图像平坦区域平滑，在边缘处保留变化。
    L = mean( |dI| * exp(-alpha * |dImg|) )
    """
    # I: B,1,H,W ; img: B,3,H,W
    # compute gradients
    I_dx = gradient_x(I)
    I_dy = gradient_y(I)
    img_dx = gradient_x(img).abs().mean(dim=1, keepdim=True)  # average across channels
    img_dy = gradient_y(img).abs().mean(dim=1, keepdim=True)

    wx = torch.exp(-alpha * img_dx)
    wy = torch.exp(-alpha * img_dy)

    loss_x = torch.mean(torch.abs(I_dx) * wx)
    loss_y = torch.mean(torch.abs(I_dy) * wy)
    return loss_x + loss_y

def reflectance_consistency_loss(R: torch.Tensor):
    """
    一个简单的正则化：反射率颜色分布不应过于偏离（可以鼓励通道一致性）
    例如：鼓励每个像素三个通道的标准差小（颜色保真）
    """
    # R: B,3,H,W
    mean = R.mean(dim=1, keepdim=True)  # B,1,H,W
    var = torch.mean((R - mean) ** 2)
    return var



criterion_seg = LovaszLossSoftmax()
criterion_dice = DiceLoss()


# ----------------- 推理用数据集 -----------------
class TestDataset(Dataset):
    def __init__(self, dark_dir, mask_dir, scale=1):
        self.dark_dir = dark_dir
        self.mask_dir = mask_dir
        self.scale = scale

        # 只取 rgb_ 开头的文件
        self.img_names = [f for f in os.listdir(dark_dir) if f.startswith('rgb_')]
        logging.info(f'Creating test dataset with {len(self.img_names)} examples')

    def __len__(self):
        return len(self.img_names)

    @classmethod
    def preprocess(cls, pil_img, is_mask=False):
        newW, newH = 384, 384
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
        mask_path = osp.join(self.mask_dir, f'label_{suffix}')

        dark = Image.open(dark_path)
        mask = Image.open(mask_path)

        dark = self.preprocess(dark)
        mask = self.preprocess(mask, is_mask=True)

        return {
            'dark': torch.from_numpy(dark),
            'mask': torch.from_numpy(mask).long().squeeze(0)
        }


# ----------------- mIoU 计算 -----------------
def calculate_miou(preds, labels, num_classes):
    ious = []
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (labels == cls)
        intersection = (pred_inds & target_inds).sum()
        union = (pred_inds | target_inds).sum()
        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append(intersection / union)
    return np.nanmean(ious)


def inference_and_evaluate(net, device, num_classes):
    cfg = UNetConfig()
    test_dataset = TestDataset(getattr(cfg, 'test_dark_dir', './dat3/test/dark'),
                               getattr(cfg, 'test_mask_dir', './dat3/test/mask'))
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
            labels = batch['mask'].cpu().numpy().squeeze()

            logits,_,_ = net(dark)
            preds = torch.argmax(logits, dim=1).cpu().numpy().squeeze()

            all_preds.append(preds)
            all_labels.append(labels)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    miou = calculate_miou(all_preds, all_labels, num_classes)
    return miou


# ----------------- 训练 Stage-3 -----------------
def train_stage3(net: Stage3Model, cfg, device):
    dataset = BasicDataset(cfg.image_dir, cfg.mask_dir, cfg.dark_dir, cfg.depth_dir, cfg.scale)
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

    writer = SummaryWriter(comment=f'Stage3_LR_{cfg.lr}_BS_{cfg.batch_size}_SCALE_{cfg.scale}')
    global_step = 0

    logging.info(f'''Starting Stage-3 training:
        Epochs:          {cfg.epochs}
        Batch size:      {cfg.batch_size}
        Learning rate:   {cfg.lr}
        Optimizer:       {cfg.optimizer}
        Training size:   {n_train}
        Device:          {device}
        Images scaling:  {cfg.scale}
    ''')

    # 优化器
    if cfg.optimizer == 'Adam':
        optimizer = optim.Adam(net.parameters(), lr=cfg.lr)
    elif cfg.optimizer == 'RMSprop':
        optimizer = optim.RMSprop(net.parameters(), lr=cfg.lr, weight_decay=getattr(cfg, 'weight_decay', 0))
    else:
        optimizer = optim.SGD(net.parameters(), lr=cfg.lr, momentum=getattr(cfg, 'momentum', 0.9),
                              weight_decay=getattr(cfg, 'weight_decay', 0), nesterov=getattr(cfg, 'nesterov', False))

    scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                               milestones=getattr(cfg, 'lr_decay_milestones', [30, 60]),
                                               gamma=getattr(cfg, 'lr_decay_gamma', 0.1))

    best_miou = 0.0

    for epoch in range(cfg.epochs):
        net.train()
        epoch_loss = 0.0

        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{cfg.epochs}', unit='img') as pbar:
            for batch in train_loader:
                batch_dark = batch['dark'].to(device=device, dtype=torch.float32)
                batch_normal = batch['image'].to(device=device, dtype=torch.float32)
                mask_type = torch.float32 if cfg.n_classes == 1 else torch.long
                batch_masks = batch['mask'].to(device=device, dtype=mask_type)

                logits, R, I = net(batch_dark)

                recon = R * I  # broadcast

                # losses
                loss_rec = l1_loss(recon, batch_normal)
                loss_smooth = edge_aware_smoothness(I, batch_normal, alpha=10.0)
                loss_refl = reflectance_consistency_loss(R)
                
                loss_lova = criterion_seg(logits, batch_masks)
                loss_dice = criterion_dice(logits, batch_masks)


                loss = loss_dice * 0.5 + loss_lova + loss_rec * 0.25 + loss_refl * 0.25

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                writer.add_scalar('Loss/train_step', loss.item(), global_step)
                writer.add_scalar('model/lr', optimizer.param_groups[0]['lr'], global_step)

                pbar.set_postfix({"loss": loss.item()})
                pbar.update(batch_dark.shape[0])
                global_step += 1

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        logging.info(f'[Stage-3][Epoch {epoch+1}] avg_train_loss={avg_train_loss:.6f}')

        # ---- 推理测试，计算 mIoU ----
        miou = inference_and_evaluate(net, device, cfg.n_classes)
        logging.info(f'[Stage-3][Epoch {epoch+1}] mIoU={miou:.4f}')
        writer.add_scalar('Metric/mIoU', miou, epoch + 1)

        scheduler.step()
        os.makedirs(cfg.checkpoints_dir, exist_ok=True)
        save_dir = osp.join(cfg.checkpoints_dir, f'epoch_{epoch+1:03d}')
        net.save_state(save_dir)
        logging.info(f'[Stage-3] Epoch checkpoint saved to {save_dir}')

        # ---- 每 20 个 epoch 保存一次（epoch 从 0 开始，所以要 +1）----
        if ((epoch + 1) % 20 == 0):
            os.makedirs(cfg.checkpoints_dir, exist_ok=True)
            save_dir = osp.join(cfg.checkpoints_dir, f'epoch_{epoch+1:03d}')
            net.save_state(save_dir)
            logging.info(f'[Stage-3] Checkpoint saved at epoch {epoch+1} -> {save_dir}')

        # 保存模型
        if miou > best_miou:
            best_miou = miou
            os.makedirs(cfg.checkpoints_dir, exist_ok=True)
            net.save_state(cfg.checkpoints_dir)
            logging.info(f'[Stage-3] New best model (mIoU={miou:.4f}) saved at epoch {epoch+1}')

    writer.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    cfg = UNetConfig()

    # Load pretrained Stage-1 / Stage-2 artifacts
    curve_bank = BrightnessCurveBank(num_curves=12, resolution=256)
    brightness_codebook = FeatureMapCodebook(num_slots=12)
    structure_codebook = StructureProtoCodebook(num_slots=12)
    curve_path = os.path.join(cfg.checkpoints_dir_s1, 'brightness_curves.pt')
    if os.path.exists(curve_path):
        state = torch.load(curve_path, map_location=device)
        curve_bank.raw_curves.data.copy_(state.get('curve_params', state.get('raw_curves')).to(device))
        if 'num_observed' in state:
            curve_bank.num_observed.copy_(state['num_observed'].to(device))
    brightness_path = os.path.join(cfg.checkpoints_dir_s1, 'brightness_codebook.pt')
    if os.path.exists(brightness_path):
        brightness_codebook.load_state(brightness_path, map_location=device)
    structure_path = os.path.join(cfg.checkpoints_dir_s2, 'structure_codebook.pt')
    if os.path.exists(structure_path):
        structure_codebook.load_state(structure_path, map_location=device)

    pretrained_stage1 = {'curve_bank': curve_bank, 'brightness_codebook': brightness_codebook}
    pretrained_stage2 = {'structure_codebook': structure_codebook}

    net = Stage3Model(pretrained_stage1=pretrained_stage1,
                      pretrained_stage2=pretrained_stage2,
                      encoder_base_ch=cfg.base_ch,
                      encoder_levels=cfg.encoder_levels,
                      num_classes=cfg.n_classes,
                      device=device)
    net.to(device=device)

    try:
        train_stage3(net=net, cfg=cfg, device=device)
    except KeyboardInterrupt:
        net.save_state('INTERRUPTED_stage3')
        logging.info('Saved interrupt state for Stage-3')
        sys.exit(0)
