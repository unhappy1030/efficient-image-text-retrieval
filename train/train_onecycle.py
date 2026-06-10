import os
import logging
import argparse
import yaml
import random
import numpy as np
from datetime import datetime

import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from transformers import CLIPTokenizer
import open_clip
from open_clip.loss import ClipLoss

from dataset import build_datasets, ShardShuffleSampler


def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0):
    """Linear warmup → Cosine decay 스케줄러."""
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_lr_ratio, cosine)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


'''
Train command

# EVA02
python train.py --config configs/eva02.yaml

# DFN
python train.py --config configs/dfn.yaml

python train.py --config configs/dfn_transformed4.yaml

python train.py --config configs/openclip_vit_b16.yaml

TensorBoard
# EVA02
tensorboard --logdir checkpoints/eva02-clip-b16/tensorboard

# DFN
tensorboard --logdir checkpoints/dfn-clip-b16/tensorboard

# DFN
tensorboard --logdir checkpoints/dfn-clip-b16-transformed2/tensorboard

# 두 모델 동시에 비교
tensorboard --logdir checkpoints/
'''

class CLIPTrainWrapper(torch.nn.Module):
    """DataParallel용 wrapper: (images, tokens) → (img_feats, txt_feats)"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, tokens):
        img_feats = self.model.encode_image(images)
        txt_feats = self.model.encode_text(tokens)
        return img_feats, txt_feats


def setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'train_{timestamp}.log')

    logger = logging.getLogger('train')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # 파일 핸들러 (DEBUG 이상 전부)
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # 콘솔 핸들러 (INFO 이상)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f'Log file: {log_path}')
    return logger


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images)
    return images, list(captions)


@torch.no_grad()
def evaluate(model, tokenizer, dataloader, device):
    """Image-to-Text Recall@1, @5, @10 계산."""
    model.eval()
    all_img_feats = []
    all_txt_feats = []

    for images, captions in dataloader:
        images = images.to(device)
        tokens = tokenizer(
            captions,
            padding='max_length',
            truncation=True,
            max_length=77,
            return_tensors='pt',
        )['input_ids'].to(device)

        img_feats = model.encode_image(images)
        txt_feats = model.encode_text(tokens)

        img_feats = F.normalize(img_feats, dim=-1)
        txt_feats = F.normalize(txt_feats, dim=-1)

        all_img_feats.append(img_feats.cpu())
        all_txt_feats.append(txt_feats.cpu())

    all_img_feats = torch.cat(all_img_feats)  # (N, D)
    all_txt_feats = torch.cat(all_txt_feats)  # (N, D)

    sim = all_img_feats @ all_txt_feats.T

    recalls = {}
    for k in [1, 5, 10]:
        top_k = sim.topk(k, dim=1).indices
        correct = sum(
            i in top_k[i].tolist() for i in range(len(sim))
        )
        recalls[f'R@{k}'] = correct / len(sim)

    return recalls


def train(cfg):
    set_seed(cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_dir = cfg['checkpoint_dir']
    log_dir  = os.path.join(ckpt_dir, 'logs')
    logger   = setup_logger(log_dir)
    tb_dir   = os.path.join(ckpt_dir, 'tensorboard')
    writer   = SummaryWriter(log_dir=tb_dir)
    logger.info(f'TensorBoard log dir: {tb_dir}')

    # ── 모델 로드 ──────────────────────────────────────────
    model_name = cfg['model_name']
    pretrained = cfg['pretrained']
    logger.info(f'Loading {model_name} ({pretrained}) ...')
    logger.info(f'Device: {device}  |  GPUs: {torch.cuda.device_count()}')

    model_kwargs = cfg.get('model_kwargs', {})
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, **model_kwargs
    )
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})
    logger.info('Tokenizer: openai/clip-vit-base-patch32 (CLIPTokenizer) — leaderboard 채점 방식 일치')
    model = model.to(device).float()

    # 리더보드 채점과 동일한 전처리: resize → /255.0 (CLIP 정규화 없음)
    img_size = cfg.get('image_size', 224)
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),   # HWC uint8 → CHW float32, /255.0
    ])
    transform_train = eval_transform
    transform_val   = eval_transform
    logger.info(f'Preprocess: Resize({img_size}) + ToTensor (/255.0) — leaderboard 채점 방식 일치')

    # ── Image Encoder Freeze (옵션) ────────────────────────
    if cfg.get('freeze_image_encoder', False):
        for param in model.visual.parameters():
            param.requires_grad = False
        n_frozen = sum(p.numel() for p in model.visual.parameters())
        n_total  = sum(p.numel() for p in model.parameters())
        logger.info(
            f'Image encoder frozen  ({n_frozen/1e6:.1f}M / {n_total/1e6:.1f}M params frozen, '
            f'학습 파라미터: {(n_total-n_frozen)/1e6:.1f}M)'
        )
    else:
        logger.info('All parameters trainable')

    train_model = CLIPTrainWrapper(model)
    if torch.cuda.device_count() > 1:
        logger.info(f'Using {torch.cuda.device_count()} GPUs (DataParallel)')
        train_model = torch.nn.DataParallel(train_model)

    # ── 데이터 로드 ────────────────────────────────────────
    logger.info('Building datasets ...')
    train_dataset, val_dataset = build_datasets(cfg, transform_train, transform_val)
    logger.info(f'Train: {len(train_dataset):,}  |  Val: {len(val_dataset):,}')

    train_sampler = ShardShuffleSampler(train_dataset, seed=cfg.get('seed', 42))
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        sampler=train_sampler,
        num_workers=cfg.get('num_workers', 8),
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.get('val_batch_size', 64),
        shuffle=False,
        num_workers=cfg.get('num_workers', 8),
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # ── Optimizer & Scheduler ──────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, train_model.parameters()),
        lr=cfg['lr'],
        weight_decay=cfg.get('weight_decay', 0.2),
    )
    total_steps = len(train_loader) * cfg['epochs']
    if 'warmup_ratio' in cfg:
        warmup_steps = int(total_steps * cfg['warmup_ratio'])
    else:
        warmup_steps = cfg.get('warmup_steps', 100)
    min_lr_ratio = cfg.get('min_lr_ratio', 0.0)
    scheduler_type = cfg.get('scheduler', 'onecycle')
    if scheduler_type == 'cosine':
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio)
        logger.info(
            f'Scheduler: LinearWarmup+CosineDecay  total_steps={total_steps}  '
            f'warmup_steps={warmup_steps}  min_lr_ratio={min_lr_ratio}'
        )
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg['lr'], total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
        )
        logger.info(f'Scheduler: OneCycleLR  total_steps={total_steps}  warmup_steps={warmup_steps}')

    logger.info(
        f'Optimizer: AdamW  lr={cfg["lr"]}  wd={cfg.get("weight_decay", 0.2)}'
    )
    logger.info(
        f'Epochs: {cfg["epochs"]}  |  Steps/epoch: {len(train_loader)}  |  Batch: {cfg["batch_size"]}'
    )

    # ── Loss ───────────────────────────────────────────────
    loss_fn = ClipLoss()

    # ── 체크포인트 경로 ────────────────────────────────────
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, 'best.pt')
    last_ckpt_path = os.path.join(ckpt_dir, 'last.pt')

    best_recall = 0.0
    start_epoch = 1

    precision = cfg.get('precision', 'fp32')
    use_amp = precision in ('fp16', 'bf16')
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(precision == 'fp16'))
    logger.info(f'Precision: {precision}')

    # ── Resume ────────────────────────────────────────────
    if os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            if 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])
            start_epoch = ckpt['epoch'] + 1
            best_recall = ckpt.get('best_recall', 0.0)
            logger.info(
                f'Resumed from epoch {ckpt["epoch"]}  |  best R@10={best_recall:.4f}'
            )
        else:
            logger.warning('Found legacy checkpoint (weights only), starting fresh.')

    # ── 학습 루프 ──────────────────────────────────────────
    logger.info('=' * 60)
    logger.info('Training start')
    logger.info('=' * 60)

    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, cfg['epochs'] + 1):
        train_model.train()
        total_loss = 0.0
        n_steps = 0

        for step, (images, captions) in enumerate(train_loader, 1):
            images = images.to(device)
            tokens = tokenizer(
                captions,
                padding='max_length',
                truncation=True,
                max_length=77,
                return_tensors='pt',
            )['input_ids'].to(device)

            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                img_feats, txt_feats = train_model(images, tokens)
                img_feats = F.normalize(img_feats, dim=-1)
                txt_feats = F.normalize(txt_feats, dim=-1)
                loss = loss_fn(img_feats, txt_feats, model.logit_scale.exp())

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            n_steps += 1
            global_step += 1

            writer.add_scalar('train/loss_step', loss.item(), global_step)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)

            if step % 100 == 0:
                logger.info(
                    f'Epoch [{epoch:>3}/{cfg["epochs"]}] '
                    f'Step [{step:>5}/{len(train_loader)}] '
                    f'loss={total_loss/n_steps:.4f}  '
                    f'lr={scheduler.get_last_lr()[0]:.2e}'
                )

        avg_loss = total_loss / n_steps
        logger.info('-' * 60)
        logger.info(
            f'Epoch [{epoch:>3}/{cfg["epochs"]}] done  |  avg_loss={avg_loss:.4f}'
        )

        writer.add_scalar('train/loss_epoch', avg_loss, epoch)
        writer.add_scalar('train/logit_scale', model.logit_scale.item(), epoch)

        # ── Validation ─────────────────────────────────────
        recalls = evaluate(model, tokenizer, val_loader, device)
        r_at_10 = recalls['R@10']
        logger.info(
            f'Val  R@1={recalls["R@1"]:.4f}  '
            f'R@5={recalls["R@5"]:.4f}  '
            f'R@10={r_at_10:.4f}'
        )

        writer.add_scalar('val/R@1',  recalls['R@1'],  epoch)
        writer.add_scalar('val/R@5',  recalls['R@5'],  epoch)
        writer.add_scalar('val/R@10', r_at_10,         epoch)

        # last 체크포인트 (재개용 전체 상태 저장)
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_recall': best_recall,
        }, last_ckpt_path)

        # best 체크포인트 (weights만)
        if r_at_10 > best_recall:
            best_recall = r_at_10
            torch.save(model.state_dict(), best_ckpt_path)
            logger.info(
                f'Best checkpoint saved  R@10={best_recall:.4f} -> {best_ckpt_path}'
            )

        logger.info('-' * 60)

    writer.close()
    logger.info('=' * 60)
    logger.info(f'Training done.  Best R@10={best_recall:.4f}')
    logger.info(f'Checkpoint: {best_ckpt_path}')
    logger.info('=' * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to config yaml')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    train(cfg)
