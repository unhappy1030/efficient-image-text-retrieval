"""
로컬 best.pt로 샘플 데이터(56장, 211텍스트) Recall@10 계산.
QAI Hub 없이 PyTorch 모델 직접 사용.

Usage:
    python eval_local.py --config ../configs/b200_dfn2.yaml
    python eval_local.py --config ../configs/b200_dfn2.yaml --checkpoint ../checkpoints/b200-dfn-clip-b16_2/best.pt
"""
import os
import sys
import argparse
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import CLIPTokenizer
import open_clip

sys.path.insert(0, os.path.dirname(__file__))
from leaderboard_inference import evaluate_track1

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset')
IMG_DIR     = os.path.join(DATASET_DIR, 'images')
IMG_LIST    = os.path.join(DATASET_DIR, 'img_list.csv')
TXT_LIST    = os.path.join(DATASET_DIR, 'txt_list.csv')


@torch.no_grad()
def encode_images(model, transform, img_names, device):
    feats = []
    for name in img_names:
        path = os.path.join(IMG_DIR, name)
        img = Image.open(path).convert('RGB')
        img = transform(img).unsqueeze(0).to(device)
        f = model.encode_image(img)
        feats.append(f.cpu().numpy())
    return np.vstack(feats)  # (N, D)


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=64):
    feats = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        tokens = tokenizer(
            batch,
            padding='max_length',
            truncation=True,
            max_length=77,
            return_tensors='pt',
        )['input_ids'].to(device)
        f = model.encode_text(tokens)
        feats.append(f.cpu().numpy())
    return np.vstack(feats)  # (M, D)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     required=True, help='Config yaml 경로')
    parser.add_argument('--checkpoint', default=None,  help='체크포인트 경로 (기본: checkpoint_dir/best.pt)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_path = args.checkpoint or os.path.join(cfg['checkpoint_dir'], 'best.pt')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── 모델 로드 ────────────────────────────────────────────
    print(f'Loading model: {cfg["model_name"]} ({cfg["pretrained"]})')
    model_kwargs = cfg.get('model_kwargs', {})
    model, _, _ = open_clip.create_model_and_transforms(
        cfg['model_name'], pretrained=cfg['pretrained'], **model_kwargs
    )
    print(f'Loading checkpoint: {ckpt_path}')
    state = torch.load(ckpt_path, map_location='cpu')
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    model.load_state_dict(state)
    model = model.to(device).eval()

    # ── 전처리 (리더보드와 동일) ──────────────────────────────
    img_size = cfg.get('image_size', 224)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})

    # ── 데이터 로드 ──────────────────────────────────────────
    df_img = pd.read_csv(IMG_LIST)
    df_txt = pd.read_csv(TXT_LIST)
    img_names = df_img.iloc[:, 0].tolist()
    texts     = df_txt.iloc[:, 1].tolist()

    print(f'Images: {len(img_names)}  |  Texts: {len(texts)}')

    # ── 인코딩 ───────────────────────────────────────────────
    print('Encoding images...')
    img_feats = encode_images(model, transform, img_names, device)

    print('Encoding texts...')
    txt_feats = encode_texts(model, tokenizer, texts, device)

    # ── Recall@10 ────────────────────────────────────────────
    recall = evaluate_track1(img_feats, txt_feats, TXT_LIST, IMG_LIST, k=10)
    print(f'\n{"="*40}')
    print(f'Sample Recall@10 : {recall:.4f}')
    print(f'{"="*40}')
    print(f'Checkpoint: {ckpt_path}')


if __name__ == '__main__':
    main()
