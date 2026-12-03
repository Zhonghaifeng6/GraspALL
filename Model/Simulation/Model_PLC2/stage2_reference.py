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
from losses import LovaszLossSoftmax
from utils.dataset import BasicDataset
from config import UNetConfig

# Stage2 模型
from model_two import Stage2Model
from model_one import BrightnessCurveBank, FeatureMapCodebook

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

criterion_L1 = nn.L1Loss()
criterion_L2 = nn.MSELoss()
cfg = UNetConfig()
criterion_seg = LovaszLossSoftmax()


# ----------------- 推理用数据集 -----------------
class TestDataset(Dataset):
    def __init__(self, dark_dir, normal_dir, depth_dir, mask_dir, scale=1):
        self.dark_dir = dark_dir
        self.normal_dir = normal_dir
        self.depth_dir = depth_dir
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
        normal_path = osp.join(self.normal_dir, f'rgb_{suffix}')
        depth_path = osp.join(self.depth_dir, f'depth_{suffix}')
        mask_path = osp.join(self.mask_dir, f'label_{suffix}')

        dark = Image.open(dark_path)
        normal = Image.open(normal_path)
        depth = Image.open(depth_path)
        mask = Image.open(mask_path)

        dark = self.preprocess(dark)
        normal = self.preprocess(normal)
        depth = self.preprocess(depth)
        mask = self.preprocess(mask, is_mask=True)

        return {
            'dark': torch.from_numpy(dark),
            'normal': torch.from_numpy(normal),
            'depth': torch.from_numpy(depth),
            'mask': torch.from_numpy(mask)
        }



def inference_and_evaluate(net, device):
    test_dataset = TestDataset(getattr(cfg, 'test_dark_dir', './dat3/test/dark'),
                               getattr(cfg, 'test_image_dir', './dat3/test/image'),
                               getattr(cfg, 'test_depth_dir', './dat3/test/depth'),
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
            labels = batch['normal'].to(device=device, dtype=torch.float32)
            depth = batch['depth'].to(device=device, dtype=torch.float32)
            batch_mask = batch['mask'].to(device=device, dtype=torch.float32)  # 输入正常光

            # 如果 mask 背景是黑色 (0,0,0)，前景有颜色
            # fore_mask = (batch_mask.sum(dim=1, keepdim=True) > 0).float()  # [B,1,H,W] 前景为1，背景为0
            # # 扩展通道与 batch_imgs 匹配
            # fore_mask_expand = fore_mask.repeat(1, labels.shape[1], 1, 1)  # [B,C,H,W]
            # # 生成前景图
            # fore_img = labels * fore_mask_expand

            label = batch_canny(labels).to(device)  # (B,1,H,W)

            # 前向推理
            logits, _ = net(dark, depth)   # (B,1,H,W)

            # 记录预测与标签
            all_preds.append(logits)
            all_labels.append(label)

    # 拼接 batch 结果
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # ⚠️ 二分类交叉熵损失（需要 logits 未经过 sigmoid）
    BCE = F.binary_cross_entropy_with_logits(all_preds, all_labels)

    return BCE.item()



def batch_canny(batch_imgs: torch.Tensor, low_thresh=50, high_thresh=130) -> torch.Tensor:
    from model_two import compute_canny_edges
    return compute_canny_edges(batch_imgs, low_thresh, high_thresh)



def train_net_stage2(net: Stage2Model, cfg, device):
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

    writer = SummaryWriter(comment=f'Stage2_LR_{cfg.lr}_BS_{cfg.batch_size}_SCALE_{cfg.scale}')
    global_step = 0

    logging.info(f'''Starting Stage-2 training:
        Epochs:          {cfg.epochs}
        Batch size:      {cfg.batch_size}
        Learning rate:   {cfg.lr}
        Optimizer:       {cfg.optimizer}
        Training size:   {n_train}
        Validation size: {n_val}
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


    best_L1 = 1.0  # 保存最佳模型

    for epoch in range(cfg.epochs):
        net.train()
        epoch_loss = 0.0

        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{cfg.epochs}', unit='img') as pbar:
            for batch in train_loader:
                low_imgs = batch['dark'].to(device=device, dtype=torch.float32)  # Stage2 输入低光图
                batch_imgs = batch['image'].to(device=device, dtype=torch.float32)  # 输入正常光
                batch_depth = batch['depth'].to(device=device, dtype=torch.float32)  # 输入正常光
                batch_mask = batch['mask'].to(device=device, dtype=torch.float32)  # 输入正常光


                label = batch_canny(batch_imgs).to(device)  # (B,1,H,W)

                # forward
                out, aux = net(low_imgs, batch_depth)
                curve_idx = aux['curve_idx']  # 匹配的亮度索引
                fused_feat = aux['fused_feat_map']  # cross_attention 后的特征 (B,C,H,W)

                # BCE loss
                loss_bce = F.binary_cross_entropy_with_logits(out, label)  # 默认 reduction='mean'

                # loss_bce = criterion_seg(out, batch_mask)

                loss_codebook = net.structure_codebook.codebook_loss(fused_feat, curve_idx)

                loss_total = loss_codebook * 0.1 + loss_bce

                # backward
                optimizer.zero_grad()
                loss_total.backward()
                optimizer.step()

                # 更新结构字典（EMA）
                with torch.no_grad():
                    net.write_codebook_from_aux(curve_idx, fused_feat)

                epoch_loss += loss_total.item()
                writer.add_scalar('Loss/train_step', loss_total.item(), global_step)
                writer.add_scalar('model/lr', optimizer.param_groups[0]['lr'], global_step)

                pbar.set_postfix({"loss": loss_total.item()})
                pbar.update(low_imgs.shape[0])
                global_step += 1

        avg_train_loss = epoch_loss / max(1, len(train_loader))
        logging.info(f'[Stage-2][Epoch {epoch+1}] avg_train_loss={avg_train_loss:.6f}')

        # ----------------- 使用测试集推理并计算 PSNR -----------------
        BCE = inference_and_evaluate(net, device=device)
        logging.info(f'[Stage-1][Epoch {epoch + 1}] BCE={BCE:.4f}')
        writer.add_scalar('BCE/test', BCE, epoch + 1)

        os.makedirs(cfg.checkpoints_dir_s2, exist_ok=True)
        epoch_dir = osp.join(cfg.checkpoints_dir_s2, f'epoch_{epoch+1:03d}')
        net.save_state(epoch_dir)
        logging.info(f'[Stage-2] Epoch checkpoint saved to {epoch_dir}')

        # ---- 推理测试，计算 mIoU ----
        # miou = inference_and_evaluate(net, device, cfg.n_classes)
        # logging.info(f'[Stage-3][Epoch {epoch+1}] mIoU={miou:.4f}')
        # writer.add_scalar('Metric/mIoU', miou, epoch + 1)

        # 如果 PSNR 提升，则保存最佳权重
        if BCE < best_L1:
            best_L1 = BCE
            os.makedirs(cfg.checkpoints_dir_s2, exist_ok=True)
            net.save_state(cfg.checkpoints_dir_s2)
            logging.info(f'[Stage-1] New best model (bce={BCE:.4f})')

        # 更新学习率
        scheduler.step()


    writer.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    cfg = UNetConfig()

    # ----------- Load Stage-1 artifacts -----------
    curve_bank = BrightnessCurveBank(num_curves=12, resolution=256, max_scale=2.0)
    curve_state = torch.load(os.path.join(cfg.checkpoints_dir_s1, 'brightness_curves.pt'), map_location=device)
    curve_bank.raw_curves.data.copy_(curve_state.get('curve_params', curve_state.get('raw_curves')).to(device))
    if 'num_observed' in curve_state:
        curve_bank.num_observed.copy_(curve_state['num_observed'].to(device))

    codebook = FeatureMapCodebook(num_slots=12)
    codebook.load_state(os.path.join(cfg.checkpoints_dir_s1, 'brightness_codebook.pt'), map_location=device)

    pretrained_stage1 = {
        'curve_bank': curve_bank,
        'brightness_codebook': codebook
    }

    # ----------- Initialize Stage-2 model -----------
    net = Stage2Model(pretrained_stage1=pretrained_stage1,
                      codebook_slots=12,
                      encoder_base_ch=cfg.base_ch,
                      encoder_levels=cfg.encoder_levels,
                      ema_momentum=0.99,
                      device=device)
    net.to(device=device)

    try:
        train_net_stage2(net=net, cfg=cfg, device=device)
    except KeyboardInterrupt:
        net.save_state('INTERRUPTED_stage2')
        logging.info('Saved interrupt state for Stage-2')
        sys.exit(0)
