"""CC12M (pixparse/cc12m-wds): HF에서 WebDataset tar N개 다운로드 → manifest 생성.

각 tar ≈ 5,500 이미지. 60 tar ≈ 330K (여유 margin).
"""
import io
import json
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path('/home/unhappy1030/repo/Track1/track1_datasets/cc12m')
TAR_DIR = ROOT / 'tars'
MANIFEST = ROOT / 'manifest.jsonl'
STATUS = ROOT / 'download_status.json'

REPO = 'pixparse/cc12m-wds'
N_TARS = 60


def main():
    TAR_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for i in range(N_TARS):
        fname = f'cc12m-train-{i:04d}.tar'
        local = TAR_DIR / fname
        if local.exists() and local.stat().st_size > 0:
            print(f'  [{i+1}/{N_TARS}] skip (exists): {fname}')
            downloaded.append(local)
            continue
        print(f'  [{i+1}/{N_TARS}] downloading: {fname}')
        p = hf_hub_download(REPO, fname, repo_type='dataset', local_dir=TAR_DIR, local_dir_use_symlinks=False)
        downloaded.append(Path(p))

    print(f'[cc12m] {len(downloaded)} tars ready. Building manifest…')
    n = 0
    with open(MANIFEST, 'w') as out:
        for tar_path in downloaded:
            with tarfile.open(tar_path, 'r') as tf:
                # WebDataset: group by key prefix (before first '.')
                groups: dict[str, dict] = {}
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    key = m.name.split('.', 1)[0]
                    ext = m.name.split('.', 1)[1] if '.' in m.name else ''
                    groups.setdefault(key, {})[ext] = m
                for key, parts in groups.items():
                    caption_member = parts.get('txt')
                    img_exts = [e for e in parts if e.lower() in ('jpg', 'jpeg', 'png', 'webp')]
                    if not caption_member or not img_exts:
                        continue
                    cap = tf.extractfile(caption_member).read().decode('utf-8', errors='ignore').strip()
                    if not cap:
                        continue
                    rec = {
                        'key':        f'cc12m_{tar_path.stem}_{key}',
                        'image_ref':  f'TAR::{tar_path.relative_to(ROOT.parent)}::{key}.{img_exts[0]}',
                        'captions':   [cap],
                        'extra':      {},
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    n += 1

    STATUS.write_text(json.dumps({'status': 'ok', 'n_records': n, 'n_tars': len(downloaded)}, indent=2))
    print(f'[cc12m] done: {n:,} records from {len(downloaded)} tars → {MANIFEST}')


if __name__ == '__main__':
    main()
