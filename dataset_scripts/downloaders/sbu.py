"""SBU Captions: Rice University 원본 tar.gz에서 URL/caption 추출 → img2dataset."""
import json
import random
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from common.img2dataset_crawl import _run_img2dataset, _build_manifest

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/sbu')
META_DIR = ROOT / 'metadata'
TAR_DIR = ROOT / 'tars'
TSV = ROOT / 'url_list.parquet'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

URL_SRC = 'https://www.cs.rice.edu/~vo9/sbucaptions/sbu-captions-all.tar.gz'
TARGET = 300_000
SEED = 42


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)

    tar_src = META_DIR / 'sbu-captions-all.tar.gz'
    if not tar_src.exists() or tar_src.stat().st_size < 45 * 1024 * 1024:  # ~47MB 완본
        print(f'[sbu] downloading {URL_SRC}')
        subprocess.run(
            ['curl', '-L', '--fail', '-C', '-', '--retry', '10',
             '--retry-delay', '30', '--retry-all-errors',
             '--max-time', '3600', '-o', str(tar_src), URL_SRC],
            check=True,
        )

    # archive has sbu-captions-all.json with {image_urls: [...], captions: [...]}
    print('[sbu] extracting caption JSON')
    urls, caps = [], []
    with tarfile.open(tar_src, 'r:gz') as tf:
        for m in tf.getmembers():
            # Skip macOS resource forks (._foo.json)
            if m.name.endswith('.json') and '/._' not in m.name and not Path(m.name).name.startswith('._'):
                data = json.loads(tf.extractfile(m).read().decode('utf-8', errors='ignore'))
                urls = data.get('image_urls', [])
                caps = data.get('captions', [])
                break

    rows = [(u, c) for u, c in zip(urls, caps)
             if u and c and str(u).startswith(('http://', 'https://'))]
    print(f'[sbu] {len(rows):,} rows total')
    random.Random(SEED).shuffle(rows)
    rows = rows[: TARGET * 2]

    df = pd.DataFrame(rows, columns=['url', 'caption'])
    df['caption'] = df['caption'].astype(str).str.strip()
    df = df[df['caption'].str.len() > 2]
    df.to_parquet(TSV, index=False)
    print(f'[sbu] url list → {TSV} ({len(df):,} rows)')

    TAR_DIR.mkdir(exist_ok=True)
    if not any(TAR_DIR.glob('*.tar')):
        _run_img2dataset(TSV, TAR_DIR)

    n = _build_manifest(TAR_DIR, 'sbu', MANIFEST, ROOT.parent)
    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[sbu] done: {n:,} records')


if __name__ == '__main__':
    main()
