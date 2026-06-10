"""Flickr30k: HF에서 이미지 zip + caption csv 다운로드."""
import csv
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/flickr30k')
IMG_DIR = ROOT / 'images'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    print('[flickr30k] downloading zip + csv from HF…')
    zip_path = hf_hub_download('nlphuji/flickr30k', 'flickr30k-images.zip', repo_type='dataset')
    csv_path = hf_hub_download('nlphuji/flickr30k', 'flickr_annotations_30k.csv', repo_type='dataset')

    print(f'[flickr30k] extracting {zip_path} → {IMG_DIR}')
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith('.jpg'):
                with zf.open(name) as src, open(IMG_DIR / Path(name).name, 'wb') as dst:
                    shutil.copyfileobj(src, dst)

    print(f'[flickr30k] building manifest from {csv_path}')
    n = 0
    with open(csv_path) as f, open(MANIFEST, 'w') as out:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['filename']
            captions = eval(row['raw'])  # list of 5 strings
            img_path = IMG_DIR / filename
            if not img_path.exists():
                continue
            rec = {
                'key':        f'flickr30k_{Path(filename).stem}',
                'image_path': str(img_path.relative_to(ROOT.parent)),
                'captions':   captions,
                'extra':      {'split': row.get('split', '')},
            }
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1

    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[flickr30k] done: {n:,} records → {MANIFEST}')


if __name__ == '__main__':
    main()
