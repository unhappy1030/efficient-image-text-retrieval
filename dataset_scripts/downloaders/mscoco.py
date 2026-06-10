"""MS-COCO train2014: zip + annotations JSON 직접 다운로드."""
import json
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/mscoco')
IMG_DIR = ROOT / 'images'
META_DIR = ROOT / 'metadata'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

URL_IMAGES = 'http://images.cocodataset.org/zips/train2014.zip'
URL_ANNS   = 'http://images.cocodataset.org/annotations/annotations_trainval2014.zip'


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

    imgs_zip = META_DIR / 'train2014.zip'
    anns_zip = META_DIR / 'annotations_trainval2014.zip'
    curl(URL_IMAGES, imgs_zip)
    curl(URL_ANNS,   anns_zip)

    print(f'[mscoco] extracting images → {IMG_DIR}')
    with zipfile.ZipFile(imgs_zip) as zf:
        for name in zf.namelist():
            if name.endswith('.jpg'):
                with zf.open(name) as src, open(IMG_DIR / Path(name).name, 'wb') as dst:
                    shutil.copyfileobj(src, dst)

    print(f'[mscoco] extracting annotations')
    with zipfile.ZipFile(anns_zip) as zf:
        zf.extractall(META_DIR)
    ann_json = META_DIR / 'annotations' / 'captions_train2014.json'

    print(f'[mscoco] building manifest from {ann_json}')
    data = json.loads(ann_json.read_text())
    img_by_id = {im['id']: im for im in data['images']}
    caps_by_id: dict[int, list[str]] = defaultdict(list)
    for a in data['annotations']:
        caps_by_id[a['image_id']].append(a['caption'].strip())

    n = 0
    with open(MANIFEST, 'w') as out:
        for img_id, img in img_by_id.items():
            fn = img['file_name']
            img_path = IMG_DIR / fn
            if not img_path.exists():
                continue
            caps = caps_by_id.get(img_id, [])
            if not caps:
                continue
            rec = {
                'key':        f'mscoco_{img_id:012d}',
                'image_path': str(img_path.relative_to(ROOT.parent)),
                'captions':   caps,
                'extra':      {'image_id': img_id},
            }
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1

    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[mscoco] done: {n:,} records → {MANIFEST}')


if __name__ == '__main__':
    main()
