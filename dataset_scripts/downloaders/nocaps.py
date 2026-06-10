"""NoCaps: OpenImages val 이미지 + 10 human caption/image.

test split은 캡션이 공개되지 않아 skip (evaluation-only).
"""
import io
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/nocaps')
IMG_DIR = ROOT / 'images'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'
REPO = 'lmms-lab/NoCaps'


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(exist_ok=True)
    api = HfApi()
    files = sorted(f for f in api.list_repo_files(REPO, repo_type='dataset')
                    if f.endswith('.parquet') and 'validation' in f)
    print(f'[nocaps] {len(files)} validation parquet shards (test split has no caps, skipped)')

    n = 0
    with open(MANIFEST, 'w') as out:
        for f in files:
            print(f'  {f}')
            p = hf_hub_download(REPO, f, repo_type='dataset')
            df = pd.read_parquet(p)
            for _, row in df.iterrows():
                caps_arr = row['annotations_captions']
                if caps_arr is None or len(caps_arr) == 0:
                    continue
                caps = [str(c).strip() for c in caps_arr if c and str(c).strip()]
                if not caps:
                    continue
                img_dict = row['image']
                img_bytes = img_dict.get('bytes') if isinstance(img_dict, dict) else None
                if not img_bytes:
                    continue
                oi_id = row['image_open_images_id'] or f'row_{row["image_id"]}'
                img_path = IMG_DIR / f'{oi_id}.jpg'
                try:
                    Image.open(io.BytesIO(img_bytes)).convert('RGB').save(
                        img_path, 'JPEG', quality=90)
                except Exception as e:
                    print(f'  ! skip {oi_id}: {e}')
                    continue
                rec = {
                    'key':        f'nocaps_{oi_id}',
                    'image_path': str(img_path.relative_to(ROOT.parent)),
                    'captions':   caps,
                    'extra':      {},
                }
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                n += 1
    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[nocaps] done: {n:,} records')


if __name__ == '__main__':
    main()
