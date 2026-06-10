"""DOCCI: GCS에서 tar.gz + jsonlines 직접 다운로드."""
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/docci')
IMG_DIR = ROOT / 'images'
META_DIR = ROOT / 'metadata'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

URL_IMAGES = 'https://storage.googleapis.com/docci/data/docci_images.tar.gz'
URL_DESC   = 'https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines'


def curl(url: str, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        print(f'  skip (exists): {out.name}')
        return
    print(f'  downloading: {url}')
    subprocess.run(['curl', '-sL', '--fail', '-o', str(out), url], check=True)


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    tar_path = META_DIR / 'docci_images.tar.gz'
    desc_path = META_DIR / 'docci_descriptions.jsonlines'
    curl(URL_IMAGES, tar_path)
    curl(URL_DESC, desc_path)

    print(f'[docci] extracting {tar_path} → {IMG_DIR}')
    with tarfile.open(tar_path, 'r:gz') as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                m.name = Path(m.name).name  # flatten
                tf.extract(m, IMG_DIR)

    print(f'[docci] building manifest from {desc_path}')
    n = 0
    with open(desc_path) as f, open(MANIFEST, 'w') as out:
        for line in f:
            r = json.loads(line)
            ex_id = r['example_id']
            img = IMG_DIR / f'{ex_id}.jpg'
            if not img.exists():
                continue
            rec = {
                'key':        f'docci_{ex_id}',
                'image_path': str(img.relative_to(ROOT.parent)),
                'captions':   [r['description']],
                'extra':      {'split': r.get('split', '')},
            }
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1

    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[docci] done: {n:,} records → {MANIFEST}')


if __name__ == '__main__':
    main()
