"""RedCaps: annotations zip에서 URL 추출 → img2dataset."""
import json
import random
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).parent.parent))
from common.img2dataset_crawl import _build_url_list, _run_img2dataset, _build_manifest

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/redcaps')
META_DIR = ROOT / 'metadata'
TAR_DIR = ROOT / 'tars'
TSV = ROOT / 'url_list.parquet'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'
TARGET = 300_000
SEED = 42


def main():
    META_DIR.mkdir(parents=True, exist_ok=True)

    if not any(TAR_DIR.glob('*.tar')) if TAR_DIR.exists() else True:
        print('[redcaps] downloading annotations.zip')
        ann_zip = hf_hub_download('kdexd/red_caps', 'data/redcaps_v1.0_annotations.zip',
                                    repo_type='dataset')

        print('[redcaps] extracting URL + caption from annotation JSONs')
        rows = []
        with zipfile.ZipFile(ann_zip) as zf:
            json_names = [n for n in zf.namelist() if n.startswith('annotations/') and n.endswith('.json')]
            for jn in json_names:
                try:
                    data = json.loads(zf.read(jn).decode('utf-8'))
                    anns = data.get('annotations', data if isinstance(data, list) else [])
                    for a in anns:
                        url = a.get('url')
                        cap = a.get('caption')
                        if url and cap and url.startswith(('http://', 'https://')):
                            rows.append((url, cap))
                except Exception as e:
                    print(f'  ! skip {jn}: {e}')
                if len(rows) >= TARGET * 3:
                    break  # 충분

        print(f'[redcaps] {len(rows):,} URL rows collected, sampling {TARGET*2:,}')
        random.Random(SEED).shuffle(rows)
        rows = rows[: TARGET * 2]

        # Parquet 작성 (TSV의 특수문자 이슈 회피)
        import pandas as pd
        df = pd.DataFrame(rows, columns=['url', 'caption'])
        df['caption'] = df['caption'].astype(str).str.strip()
        df = df[df['caption'].str.len() > 2]
        df.to_parquet(TSV, index=False)
        print(f'[redcaps] url list → {TSV} ({len(df):,} rows)')

        TAR_DIR.mkdir(exist_ok=True)
        _run_img2dataset(TSV, TAR_DIR)

    n = _build_manifest(TAR_DIR, 'redcaps', MANIFEST, ROOT.parent)
    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[redcaps] done: {n:,} records')


if __name__ == '__main__':
    main()
