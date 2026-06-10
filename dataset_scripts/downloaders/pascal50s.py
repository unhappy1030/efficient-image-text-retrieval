"""Pascal-50s: Pascal VOC 2008 이미지 1K × CIDEr 저장소의 50 caption/image."""
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/pascal50s')
IMG_DIR = ROOT / 'images'
META_DIR = ROOT / 'metadata'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

VOC_TAR_URL = 'https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2008/VOCtrainval_14-Jul-2008.tar'
PASCAL50S_URL = 'https://raw.githubusercontent.com/ramavedantam/cider/master/data/pascal50S.json'


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download 50-caption JSON
    p50 = META_DIR / 'pascal50S.json'
    if not p50.exists() or p50.stat().st_size < 1024:
        print(f'[pascal50s] downloading {PASCAL50S_URL}')
        subprocess.run(
            ['curl', '-L', '--fail', '--retry', '5', '--retry-delay', '15',
             '-o', str(p50), PASCAL50S_URL],
            check=True,
        )
    entries = json.loads(p50.read_text())

    id_to_caps: dict[str, list[str]] = {}
    for e in entries:
        cap = str(e.get('caption', '')).strip()
        if not cap:
            continue
        id_to_caps.setdefault(e['image_id'], []).append(cap)
    print(f'[pascal50s] {len(id_to_caps):,} unique images, '
          f'~{sum(len(v) for v in id_to_caps.values())/max(len(id_to_caps),1):.1f} caps/img')

    # 2. Download VOC 2008 trainval tar (~450MB)
    voc_tar = META_DIR / 'VOCtrainval_14-Jul-2008.tar'
    if not voc_tar.exists() or voc_tar.stat().st_size < 400 * 1024 * 1024:
        print(f'[pascal50s] downloading {VOC_TAR_URL}')
        subprocess.run(
            ['curl', '-L', '--fail', '-C', '-', '--retry', '10',
             '--retry-delay', '30', '--retry-all-errors',
             '--max-time', '3600', '-o', str(voc_tar), VOC_TAR_URL],
            check=True,
        )

    # 3. Extract matching images
    wanted = set(id_to_caps.keys())
    print(f'[pascal50s] extracting {len(wanted)} images from VOC tar')
    found: set[str] = set()
    with tarfile.open(voc_tar, 'r') as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name in wanted and name not in found:
                data = tf.extractfile(m).read()
                (IMG_DIR / name).write_bytes(data)
                found.add(name)
    print(f'[pascal50s] extracted {len(found)} / {len(wanted)} images')
    missing = wanted - found
    if missing:
        print(f'[pascal50s] missing {len(missing)} (sample): {sorted(missing)[:5]}')

    # 4. Build manifest
    n = 0
    with open(MANIFEST, 'w') as out:
        for img_id in sorted(found):
            caps = id_to_caps[img_id]
            rec = {
                'key':        f'pascal50s_{img_id.replace(".jpg", "")}',
                'image_path': str((IMG_DIR / img_id).relative_to(ROOT.parent)),
                'captions':   caps,
                'extra':      {},
            }
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1
    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[pascal50s] done: {n:,} records')


if __name__ == '__main__':
    main()
