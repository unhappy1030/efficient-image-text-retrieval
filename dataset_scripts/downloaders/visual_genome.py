"""Visual Genome: Stanford에서 images.zip + images2.zip + region_descriptions.json.zip."""
import json
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/visual_genome')
IMG_DIR = ROOT / 'images'
META_DIR = ROOT / 'metadata'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

URLS = {
    'images.zip':  'https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip',
    'images2.zip': 'https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip',
    'region_descriptions.json.zip':
        'https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/region_descriptions.json.zip',
}


def curl(url: str, out: Path, max_retries: int = 5):
    """Resume-capable curl with retry. Stanford VG server is flaky."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # HEAD → expected size
    head = subprocess.run(['curl', '-sIL', url], capture_output=True, text=True)
    expected = None
    for line in head.stdout.splitlines():
        if line.lower().startswith('content-length:'):
            expected = int(line.split(':')[1].strip())
    if out.exists() and expected and out.stat().st_size == expected:
        print(f'  skip (complete): {out.name} ({expected:,} bytes)')
        return
    for attempt in range(1, max_retries + 1):
        print(f'  [{attempt}/{max_retries}] downloading: {url}')
        r = subprocess.run(['curl', '-L', '--fail', '-C', '-',
                            '--retry', '5', '--retry-delay', '10',
                            '--connect-timeout', '30', '--max-time', '7200',
                            '-o', str(out), url])
        if r.returncode == 0:
            return
        print(f'  attempt {attempt} failed (code={r.returncode}), retrying…')
    raise RuntimeError(f'curl failed after {max_retries} retries: {url}')


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    for fname, url in URLS.items():
        curl(url, META_DIR / fname)

    for fname in ('images.zip', 'images2.zip'):
        print(f'[vg] extracting {fname}')
        with zipfile.ZipFile(META_DIR / fname) as zf:
            for name in zf.namelist():
                if name.endswith('.jpg'):
                    with zf.open(name) as src, open(IMG_DIR / Path(name).name, 'wb') as dst:
                        shutil.copyfileobj(src, dst)

    print('[vg] extracting region_descriptions.json.zip')
    with zipfile.ZipFile(META_DIR / 'region_descriptions.json.zip') as zf:
        zf.extractall(META_DIR)

    rd_path = META_DIR / 'region_descriptions.json'
    print(f'[vg] building manifest from {rd_path}')
    data = json.loads(rd_path.read_text())
    # data = list of {id: image_id, regions: [{phrase, ...}, ...]}

    n = 0
    with open(MANIFEST, 'w') as out:
        for entry in data:
            img_id = entry['id']
            img_path = IMG_DIR / f'{img_id}.jpg'
            if not img_path.exists():
                continue
            # 각 region의 phrase를 모두 모아서 captions로
            caps = [r['phrase'].strip() for r in entry.get('regions', []) if r.get('phrase')]
            caps = [c for c in caps if 3 <= len(c.split()) <= 30]  # 너무 짧/길 것 필터
            if not caps:
                continue
            rec = {
                'key':        f'vg_{img_id}',
                'image_path': str(img_path.relative_to(ROOT.parent)),
                'captions':   caps[:20],  # 이미지당 최대 20개
                'extra':      {'image_id': img_id, 'n_regions_total': len(caps)},
            }
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1

    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[vg] done: {n:,} records → {MANIFEST}')


if __name__ == '__main__':
    main()
