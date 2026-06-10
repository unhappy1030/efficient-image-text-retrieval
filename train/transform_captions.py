"""
Qwen3-VL-8B-Instruct 로 이미지+캡션 → 평가 쿼리 형식으로 변환

Usage:
    python transform_captions.py --config configs/dfn.yaml
    python transform_captions.py --config configs/dfn.yaml --datasets coco flickr fg  # 일부만
    python transform_captions.py --config configs/dfn.yaml --batch_size 8 --max_tokens 40

출력:
    checkpoints/<model>/transformed_captions/
        coco_train.json
        coco_val.json
        flickr30k_train.json
        flickr30k_val.json
        coco_fg.json
        flickr_fg.json
        cc3m.json
        cc12m.json

    각 JSON 형식: {"image_key_or_tarkey": "The transformed caption"}
"""

import os
import ast
import csv
import json
import random
import tarfile
import argparse
import yaml
from io import BytesIO
from collections import defaultdict
from pathlib import Path

import base64
import torch
from PIL import Image
from io import BytesIO as _BytesIO2
from tqdm import tqdm
from vllm import LLM, SamplingParams


# ── 프롬프트 ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a concise image captioning assistant. "
    "Given an image and its original caption, rewrite it as a short, "
    "discriminative visual description in 4-12 words. "
    "Focus on the most visually distinctive attributes: color, size, texture, "
    "material, action, or state of the main subject. "
    "Start with 'The [noun]' or just '[Noun]'. No period at the end. "
    "Output only the rewritten description, nothing else."
)

def make_user_prompt(caption: str) -> str:
    return f'Original caption: "{caption}"\nRewrite it as a concise visual description.'


def image_to_base64(image: Image.Image) -> str:
    buf = _BytesIO2()
    image.save(buf, format='JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ── 이미지 로더 ────────────────────────────────────────────────────────────

def load_image_from_path(img_path: str) -> Image.Image | None:
    try:
        return Image.open(img_path).convert('RGB')
    except Exception:
        return None


def load_image_from_tar(tar_path: str, key: str,
                         tar_cache: dict) -> Image.Image | None:
    try:
        if tar_path not in tar_cache:
            tar_cache[tar_path] = tarfile.open(tar_path, 'r')
        tf = tar_cache[tar_path]
        img_bytes = tf.extractfile(tf.getmember(key + '.jpg')).read()
        return Image.open(BytesIO(img_bytes)).convert('RGB')
    except Exception:
        return None


# ── vLLM 배치 추론 ─────────────────────────────────────────────────────────

def run_batch(llm: LLM, sampling_params: SamplingParams,
              batch: list[tuple[str, Image.Image | None, str]]) -> list[str]:
    """
    batch: [(key, image, caption), ...]
    반환: [transformed_caption, ...]  (실패 시 원본 캡션 유지)
    """
    conversations = []
    for _, image, caption in batch:
        content = []
        if image is not None:
            b64 = image_to_base64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })
        content.append({"type": "text", "text": make_user_prompt(caption)})

        conversations.append([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": content},
        ])

    outputs = llm.chat(conversations, sampling_params=sampling_params)

    results = []
    for (_, _, caption), output in zip(batch, outputs):
        text = output.outputs[0].text.strip()
        # 따옴표 제거, 빈 결과 시 원본 유지
        text = text.strip('"\'')
        results.append(text if text else caption)
    return results


# ── 데이터셋별 샘플 수집 ────────────────────────────────────────────────────

def collect_coco(images_dir: str, captions_json: str,
                 existing: set, split_tag: str) -> list[tuple[str, str, str]]:
    """(key, img_path, caption) 리스트"""
    with open(captions_json) as f:
        data = json.load(f)
    id2fname = {img['id']: img['file_name'] for img in data['images']}
    id2caps  = defaultdict(list)
    for ann in data['annotations']:
        id2caps[ann['image_id']].append(ann['caption'])

    samples = []
    for img_id, fname in id2fname.items():
        key = f"{split_tag}/{fname}"
        if key in existing or img_id not in id2caps:
            continue
        img_path = os.path.join(images_dir, fname)
        caption  = random.choice(id2caps[img_id])
        samples.append((key, img_path, caption))
    return samples


def collect_flickr30k(images_dir: str, csv_path: str,
                      split: str, existing: set) -> list[tuple[str, str, str]]:
    samples = []
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] != split:
                continue
            fname = row['filename']
            key   = f"flickr30k_{split}/{fname}"
            if key in existing:
                continue
            try:
                captions = ast.literal_eval(row['raw'])
            except Exception:
                continue
            img_path = os.path.join(images_dir, fname)
            samples.append((key, img_path, random.choice(captions)))
    return samples


def collect_fg(images_dir: str, ann_json: str,
               split: str, existing: set, tag: str,
               val_ratio: float = 0.1, seed: int = 42) -> list[tuple[str, str, str]]:
    with open(ann_json) as f:
        ann = json.load(f)
    keys = sorted(ann.keys())
    rng  = random.Random(seed)
    rng.shuffle(keys)
    n_val = int(len(keys) * val_ratio)
    keys  = keys[:n_val] if split == 'val' else keys[n_val:]

    samples = []
    for k in keys:
        key = f"{tag}/{k}"
        if key in existing:
            continue
        img_path = os.path.join(images_dir, k + '.jpg')
        caption  = random.choice(ann[k])
        samples.append((key, img_path, caption))
    return samples


def collect_webdataset(manifest_csv: str, dataset_name: str,
                       split: str, existing: set) -> list[tuple[str, str, str]]:
    """key = "dataset_name:::tar_path:::sample_key" 로 저장"""
    shard_map = defaultdict(list)
    with open(manifest_csv, newline='') as f:
        for row in csv.DictReader(f):
            if row['dataset'] == dataset_name and row['split'] == split:
                shard_map[row['tar_path']].append(row['key'])

    tar_cache = {}
    samples   = []
    for tar_path, keys in shard_map.items():
        for k in keys:
            key = f"{dataset_name}:::{tar_path}:::{k}"
            if key in existing:
                continue
            # caption 미리 읽기
            try:
                if tar_path not in tar_cache:
                    tar_cache[tar_path] = tarfile.open(tar_path, 'r')
                tf = tar_cache[tar_path]
                caption = tf.extractfile(
                    tf.getmember(k + '.txt')
                ).read().decode('utf-8', errors='replace').strip()
            except Exception:
                caption = ''
            if caption:
                samples.append((key, tar_path + '|||' + k, caption))

    # tar_cache 닫기
    for tf in tar_cache.values():
        try: tf.close()
        except: pass

    return samples


# ── 처리 루프 ───────────────────────────────────────────────────────────────

def process_dataset(name: str, samples: list, out_json: str,
                    llm: LLM, sampling_params: SamplingParams,
                    batch_size: int):
    existing = {}
    if os.path.exists(out_json):
        with open(out_json) as f:
            existing = json.load(f)

    # 이미 처리된 키 건너뜀
    todo = [(k, p, c) for k, p, c in samples if k not in existing]
    print(f'\n[{name}]  총 {len(samples)}개  →  미처리 {len(todo)}개')

    tar_cache = {}

    for start in tqdm(range(0, len(todo), batch_size),
                      desc=name, unit='batch'):
        chunk = todo[start:start + batch_size]
        batch = []
        for key, path_info, caption in chunk:
            # WebDataset: "tar_path|||key"
            if '|||' in path_info:
                tar_path, k = path_info.split('|||', 1)
                image = load_image_from_tar(tar_path, k, tar_cache)
            else:
                image = load_image_from_path(path_info)
            batch.append((key, image, caption))

        transformed = run_batch(llm, sampling_params, batch)
        for (key, _, _), text in zip(batch, transformed):
            existing[key] = text

        # 중간 저장 (배치마다)
        with open(out_json, 'w') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

    # tar_cache 닫기
    for tf in tar_cache.values():
        try: tf.close()
        except: pass

    print(f'  → 저장 완료: {out_json}')
    return existing


# ── main ───────────────────────────────────────────────────────────────────

ALL_DATASETS = ['coco', 'flickr', 'fg', 'cc3m', 'cc12m']

def main(cfg: dict, dataset_filter: list, batch_size: int, max_tokens: int):
    data_root    = cfg['data_root']
    manifest_csv = cfg['manifest_csv']
    seed         = cfg.get('seed', 42)
    out_dir      = os.path.join(cfg['checkpoint_dir'], 'transformed_captions')
    os.makedirs(out_dir, exist_ok=True)

    random.seed(seed)

    # ── vLLM 모델 로드 ──────────────────────────────────────
    print('Loading Qwen3-VL-8B-Instruct ...')
    llm = LLM(
        model='Qwen/Qwen3-VL-8B-Instruct',
        max_model_len=2048,
        limit_mm_per_prompt={'image': 1},
        dtype='bfloat16',
        gpu_memory_utilization=0.85,
    )
    sampling_params = SamplingParams(
        temperature=0.1,
        max_tokens=max_tokens,
        repetition_penalty=1.05,
    )

    fg_coco_json    = os.path.join(data_root, 'MSCOCO-Flikcr30K_FG/Annotations/MSCOCO_FG_ann.json')
    fg_flickr_json  = os.path.join(data_root, 'MSCOCO-Flikcr30K_FG/Annotations/Flickr30K_FG_ann.json')

    tasks = []

    if 'coco' in dataset_filter:
        tasks += [
            ('coco_train', collect_coco(
                os.path.join(data_root, 'coco/train2014'),
                os.path.join(data_root, 'coco/annotations/captions_train2014.json'),
                set(), 'coco_train'),
             os.path.join(out_dir, 'coco_train.json')),
            ('coco_val', collect_coco(
                os.path.join(data_root, 'coco/val2014'),
                os.path.join(data_root, 'coco/annotations/captions_val2014.json'),
                set(), 'coco_val'),
             os.path.join(out_dir, 'coco_val.json')),
        ]

    if 'flickr' in dataset_filter:
        flickr_images = os.path.join(data_root, 'flickr30k/flickr30k-images')
        flickr_csv    = os.path.join(data_root, 'flickr30k/flickr_annotations_30k.csv')
        tasks += [
            ('flickr30k_train', collect_flickr30k(flickr_images, flickr_csv, 'train', set()),
             os.path.join(out_dir, 'flickr30k_train.json')),
            ('flickr30k_val',   collect_flickr30k(flickr_images, flickr_csv, 'val',   set()),
             os.path.join(out_dir, 'flickr30k_val.json')),
        ]

    if 'fg' in dataset_filter:
        tasks += [
            ('coco_fg', collect_fg(
                os.path.join(data_root, 'coco/val2014'),
                fg_coco_json, 'train', set(), 'coco_fg', seed=seed),
             os.path.join(out_dir, 'coco_fg.json')),
            ('flickr_fg', collect_fg(
                os.path.join(data_root, 'flickr30k/flickr30k-images'),
                fg_flickr_json, 'train', set(), 'flickr_fg', seed=seed),
             os.path.join(out_dir, 'flickr_fg.json')),
        ]

    if 'cc3m' in dataset_filter:
        tasks.append(
            ('cc3m', collect_webdataset(manifest_csv, 'cc3m', 'train', set()),
             os.path.join(out_dir, 'cc3m.json'))
        )

    if 'cc12m' in dataset_filter:
        tasks.append(
            ('cc12m', collect_webdataset(manifest_csv, 'cc12m', 'train', set()),
             os.path.join(out_dir, 'cc12m.json'))
        )

    total = sum(len(s) for _, s, _ in tasks)
    print(f'\n처리할 총 샘플 수: {total:,}개')
    print(f'출력 디렉토리: {out_dir}\n')

    for name, samples, out_json in tasks:
        process_dataset(name, samples, out_json, llm, sampling_params, batch_size)

    print('\n모든 데이터셋 변환 완료.')
    print(f'결과 위치: {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     required=True)
    parser.add_argument('--datasets',   nargs='+', default=ALL_DATASETS,
                        choices=ALL_DATASETS,
                        help='처리할 데이터셋 (기본: 전체)')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_tokens', type=int, default=40)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, args.datasets, args.batch_size, args.max_tokens)
