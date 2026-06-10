"""Fine-tuning 전용 학습 스크립트.

train_onecycle.py 대비 추가 기능:
  - init_checkpoint: 학습 시작 전 지정된 체크포인트로 가중치 초기화
  - sample_eval: 매 epoch 샘플 데이터(56장, 211텍스트)로 실제 리더보드 Recall@10 측정
  - log_every: 스텝 로그 주기 (소규모 데이터셋에서 100이면 너무 드물기 때문)

Usage:
    python train_finetune.py --config configs/finetune_vg_docci.yaml
"""
import os
import sys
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

# 샘플 데이터 평가 (선택)
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(SCRIPT_DIR, '..', 'pipeline')
sys.path.insert(0, PIPELINE_DIR)
try:
    import pandas as pd
    from PIL import Image as PILImage
    from leaderboard_inference import evaluate_track1
    _SAMPLE_EVAL_AVAILABLE = True
except ImportError:
    _SAMPLE_EVAL_AVAILABLE = False


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.0):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class CLIPTrainWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, tokens):
        return self.model.encode_image(images), self.model.encode_text(tokens)


def setup_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'train_{timestamp}.log')
    logger = logging.getLogger('train')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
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
    return torch.stack(images), list(captions)


@torch.no_grad()
def evaluate(model, tokenizer, dataloader, device):
    model.eval()
    all_img, all_txt = [], []
    for images, captions in dataloader:
        images = images.to(device)
        tokens = tokenizer(captions, padding='max_length', truncation=True,
                           max_length=77, return_tensors='pt')['input_ids'].to(device)
        all_img.append(F.normalize(model.encode_image(images), dim=-1).cpu())
        all_txt.append(F.normalize(model.encode_text(tokens),  dim=-1).cpu())
    img = torch.cat(all_img)
    txt = torch.cat(all_txt)
    sim = img @ txt.T
    recalls = {}
    for k in [1, 5, 10]:
        top_k = sim.topk(k, dim=1).indices
        recalls[f'R@{k}'] = sum(i in top_k[i].tolist() for i in range(len(sim))) / len(sim)
    return recalls


@torch.no_grad()
def evaluate_sample(model, tokenizer, transform, device):
    """샘플 56장 / 211텍스트로 실제 리더보드 Recall@10 계산."""
    if not _SAMPLE_EVAL_AVAILABLE:
        return None

    dataset_dir = os.path.join(PIPELINE_DIR, 'dataset')
    img_list_path = os.path.join(dataset_dir, 'img_list.csv')
    txt_list_path = os.path.join(dataset_dir, 'txt_list.csv')
    img_dir       = os.path.join(dataset_dir, 'images')

    if not os.path.exists(img_list_path):
        return None

    df_img = pd.read_csv(img_list_path)
    df_txt = pd.read_csv(txt_list_path)
    img_names = df_img.iloc[:, 0].tolist()
    texts     = df_txt.iloc[:, 1].tolist()

    model.eval()

    # 이미지 인코딩
    img_feats = []
    for name in img_names:
        img = PILImage.open(os.path.join(img_dir, name)).convert('RGB')
        img = transform(img).unsqueeze(0).to(device)
        img_feats.append(model.encode_image(img).cpu().numpy())

    # 텍스트 인코딩
    txt_feats = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i+64]
        tokens = tokenizer(batch, padding='max_length', truncation=True,
                           max_length=77, return_tensors='pt')['input_ids'].to(device)
        txt_feats.append(model.encode_text(tokens).cpu().numpy())

    import numpy as np
    img_np = np.vstack(img_feats)
    txt_np = np.vstack(txt_feats)

    return evaluate_track1(img_np, txt_np, txt_list_path, img_list_path, k=10)


def train(cfg):
    set_seed(cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt_dir = cfg['checkpoint_dir']
    log_dir  = os.path.join(ckpt_dir, 'logs')
    logger   = setup_logger(log_dir)
    tb_dir   = os.path.join(ckpt_dir, 'tensorboard')
    writer   = SummaryWriter(log_dir=tb_dir)

    # ── 모델 ──────────────────────────────────────────────────
    model_kwargs = cfg.get('model_kwargs', {})
    logger.info(f'Loading {cfg["model_name"]} ({cfg["pretrained"]}) ...')
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_name'], pretrained=cfg['pretrained'], **model_kwargs
    )
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})
    model = model.to(device).float()

    img_size = cfg.get('image_size', 224)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    transform_train = transform_val = transform
    logger.info(f'Preprocess: Resize({img_size}) + ToTensor (/255.0)')

    # ── init_checkpoint: 사전학습 가중치 로드 ─────────────────
    init_ckpt = cfg.get('init_checkpoint')
    if init_ckpt:
        if not os.path.exists(init_ckpt):
            raise FileNotFoundError(f'init_checkpoint not found: {init_ckpt}')
        state = torch.load(init_ckpt, map_location='cpu')
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        model.load_state_dict(state)
        logger.info(f'Initialized from: {init_ckpt}')
    else:
        logger.info('No init_checkpoint — starting from pretrained weights')

    # ── Image Encoder Freeze ───────────────────────────────────
    if cfg.get('freeze_image_encoder', False):
        for p in model.visual.parameters():
            p.requires_grad = False
        n_frz = sum(p.numel() for p in model.visual.parameters())
        n_tot = sum(p.numel() for p in model.parameters())
        logger.info(f'Image encoder frozen ({n_frz/1e6:.1f}M / {n_tot/1e6:.1f}M)')
    else:
        logger.info('All parameters trainable')

    train_model = CLIPTrainWrapper(model)
    if torch.cuda.device_count() > 1:
        logger.info(f'Using {torch.cuda.device_count()} GPUs (DataParallel)')
        train_model = torch.nn.DataParallel(train_model)

    # ── 데이터 ────────────────────────────────────────────────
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

    # ── Optimizer & Scheduler ──────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, train_model.parameters()),
        lr=cfg['lr'],
        weight_decay=cfg.get('weight_decay', 0.05),
    )
    total_steps  = len(train_loader) * cfg['epochs']
    warmup_steps = int(total_steps * cfg.get('warmup_ratio', 0.05)) \
                   if 'warmup_ratio' in cfg else cfg.get('warmup_steps', 50)
    min_lr_ratio = cfg.get('min_lr_ratio', 0.001)

    scheduler_type = cfg.get('scheduler', 'cosine')
    if scheduler_type == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg['lr'], total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
        )
        logger.info(f'Scheduler: OneCycleLR  total={total_steps}  warmup={warmup_steps}')
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio)
        logger.info(f'Scheduler: CosineWarmup  total={total_steps}  warmup={warmup_steps}  min_lr_ratio={min_lr_ratio}')

    logger.info(f'Optimizer: AdamW  lr={cfg["lr"]}  wd={cfg.get("weight_decay", 0.05)}')
    logger.info(f'Epochs: {cfg["epochs"]}  |  Steps/epoch: {len(train_loader)}  |  Batch: {cfg["batch_size"]}')

    loss_fn  = ClipLoss()
    log_every = cfg.get('log_every', max(1, len(train_loader) // 5))  # epoch당 5회 로그

    # ── 체크포인트 경로 ────────────────────────────────────────
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, 'best.pt')
    last_ckpt_path = os.path.join(ckpt_dir, 'last.pt')

    best_recall  = 0.0
    best_sample  = 0.0
    start_epoch  = 1

    precision = cfg.get('precision', 'bf16')
    use_amp   = precision in ('fp16', 'bf16')
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    scaler    = torch.amp.GradScaler('cuda', enabled=(precision == 'fp16'))
    logger.info(f'Precision: {precision}')

    # ── Resume ────────────────────────────────────────────────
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
            best_sample = ckpt.get('best_sample', 0.0)
            logger.info(f'Resumed from epoch {ckpt["epoch"]}  |  best val R@10={best_recall:.4f}  best sample R@10={best_sample:.4f}')

    # ── 학습 루프 ──────────────────────────────────────────────
    logger.info('=' * 60)
    logger.info('Fine-tuning start')
    logger.info('=' * 60)

    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, cfg['epochs'] + 1):
        train_sampler.set_epoch(epoch - 1)
        train_model.train()
        total_loss = 0.0
        n_steps    = 0

        for step, (images, captions) in enumerate(train_loader, 1):
            images = images.to(device)
            tokens = tokenizer(captions, padding='max_length', truncation=True,
                               max_length=77, return_tensors='pt')['input_ids'].to(device)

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

            total_loss  += loss.item()
            n_steps     += 1
            global_step += 1

            writer.add_scalar('train/loss_step', loss.item(), global_step)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)

            if step % log_every == 0:
                logger.info(
                    f'Epoch [{epoch:>3}/{cfg["epochs"]}] '
                    f'Step [{step:>4}/{len(train_loader)}] '
                    f'loss={total_loss/n_steps:.4f}  '
                    f'lr={scheduler.get_last_lr()[0]:.2e}'
                )

        avg_loss = total_loss / n_steps
        logger.info('-' * 60)
        logger.info(f'Epoch [{epoch:>3}/{cfg["epochs"]}] done  |  avg_loss={avg_loss:.4f}')
        writer.add_scalar('train/loss_epoch', avg_loss, epoch)
        writer.add_scalar('train/logit_scale', model.logit_scale.item(), epoch)

        # ── Val 평가 ───────────────────────────────────────────
        recalls = evaluate(model, tokenizer, val_loader, device)
        r_at_10 = recalls['R@10']
        logger.info(f'Val  R@1={recalls["R@1"]:.4f}  R@5={recalls["R@5"]:.4f}  R@10={r_at_10:.4f}')
        writer.add_scalar('val/R@1',  recalls['R@1'],  epoch)
        writer.add_scalar('val/R@5',  recalls['R@5'],  epoch)
        writer.add_scalar('val/R@10', r_at_10,         epoch)

        # ── 샘플 데이터 평가 (리더보드 실측) ──────────────────
        sample_recall = evaluate_sample(model, tokenizer, transform, device)
        if sample_recall is not None:
            logger.info(f'Sample R@10={sample_recall:.4f}  (56장/211텍스트 리더보드 기준)')
            writer.add_scalar('val/sample_R@10', sample_recall, epoch)

        # ── 체크포인트 저장 ────────────────────────────────────
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_recall': best_recall,
            'best_sample': best_sample,
        }, last_ckpt_path)

        # val R@10 기준 best
        if r_at_10 > best_recall:
            best_recall = r_at_10
            torch.save(model.state_dict(), best_ckpt_path)
            logger.info(f'Best (val) saved  R@10={best_recall:.4f}')

        # sample R@10 기준 best_sample.pt 별도 저장
        if sample_recall is not None and sample_recall > best_sample:
            best_sample = sample_recall
            torch.save(model.state_dict(), os.path.join(ckpt_dir, 'best_sample.pt'))
            logger.info(f'Best (sample) saved  sample_R@10={best_sample:.4f}')

        logger.info('-' * 60)

    writer.close()
    logger.info('=' * 60)
    logger.info(f'Fine-tuning done.')
    logger.info(f'  Best val    R@10 = {best_recall:.4f}')
    logger.info(f'  Best sample R@10 = {best_sample:.4f}')
    logger.info('=' * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
