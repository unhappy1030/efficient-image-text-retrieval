"""img2dataset 기반 크롤 공통 헬퍼.

Usage (다른 downloader에서 import):
    from common.img2dataset_crawl import crawl_from_hf_parquet
    crawl_from_hf_parquet(
        repo_id='google-research-datasets/conceptual_captions',
        parquet_glob='labeled/*.parquet',
        url_col='image_url', caption_col='caption',
        out_dir='/path/to/cc3m',
        target_samples=300_000,
    )
"""
import json
import subprocess
import tarfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


def _download_parquets(repo_id: str, glob_pat: str, out_dir: Path, limit_files: int | None = None):
    """HF에서 parquet 파일들을 out_dir/parquets/ 에 다운로드."""
    api = HfApi()
    files = api.list_repo_files(repo_id, repo_type='dataset')
    # simple glob match
    if '*' in glob_pat:
        prefix = glob_pat.split('*')[0]
        suffix = glob_pat.split('*')[-1]
        matches = [f for f in files if f.startswith(prefix) and f.endswith(suffix)]
    else:
        matches = [f for f in files if f == glob_pat]
    if limit_files:
        matches = matches[:limit_files]
    out_dir.mkdir(parents=True, exist_ok=True)
    local = []
    for f in matches:
        print(f'  parquet: {f}')
        p = hf_hub_download(repo_id, f, repo_type='dataset',
                             local_dir=out_dir, local_dir_use_symlinks=False)
        local.append(Path(p))
    return local


def _build_url_list(parquets: list[Path], url_col: str, caption_col: str,
                     target_samples: int, out_path: Path, seed: int = 42):
    """Parquet에서 url/caption 추출 → parquet (img2dataset input).

    out_path 확장자가 .parquet이면 parquet, 그 외엔 TSV로 저장.
    """
    frames = []
    total = 0
    for p in parquets:
        df = pd.read_parquet(p, columns=[url_col, caption_col])
        df = df.dropna(subset=[url_col, caption_col])
        df = df[df[url_col].astype(str).str.startswith(('http://', 'https://'))]
        frames.append(df)
        total += len(df)
        if total >= target_samples * 2:  # 2× margin for crawl failures
            break
    df = pd.concat(frames, ignore_index=True)
    if len(df) > target_samples * 2:
        df = df.sample(n=target_samples * 2, random_state=seed).reset_index(drop=True)
    df = df.rename(columns={url_col: 'url', caption_col: 'caption'})
    df['caption'] = df['caption'].astype(str).str.strip()
    df = df[df['caption'].str.len() > 2]
    if str(out_path).endswith('.parquet'):
        df[['url', 'caption']].to_parquet(out_path, index=False)
    else:
        df['caption'] = df['caption'].str.replace(r'[\t\r\n]+', ' ', regex=True)
        df[['url', 'caption']].to_csv(out_path, sep='\t', index=False,
                                       header=True, escapechar='\\', quoting=3)
    print(f'  url list: {out_path} ({len(df):,} rows, target={target_samples:,})')
    return out_path, len(df)


def _run_img2dataset(url_list: Path, out_dir: Path, image_size: int = 256,
                      processes: int = 4, threads: int = 32):
    """img2dataset CLI 실행. WebDataset tar 출력.

    Input: .parquet (url/caption 컬럼) — TSV은 특수문자에 약해서 parquet 강제.
    """
    img2dataset_bin = '/home/unhappy1030/miniconda3/envs/track1/bin/img2dataset'
    suffix = Path(url_list).suffix.lower()
    input_format = 'parquet' if suffix == '.parquet' else 'tsv'
    cmd = [
        img2dataset_bin,
        '--url_list', str(url_list),
        '--input_format', input_format,
        '--url_col', 'url',
        '--caption_col', 'caption',
        '--output_format', 'webdataset',
        '--output_folder', str(out_dir),
        '--processes_count', str(processes),
        '--thread_count', str(threads),
        '--image_size', str(image_size),
        '--resize_mode', 'border',
        '--encode_quality', '85',
        '--number_sample_per_shard', '10000',
        '--retries', '2',
        '--timeout', '30',
        '--save_additional_columns', '[]',
        '--enable_wandb', 'False',
        '--skip_reencode', 'False',
    ]
    print(f'  img2dataset → {out_dir}')
    subprocess.run(cmd, check=True)


def _build_manifest(tar_dir: Path, dataset_name: str, manifest_path: Path,
                     root_parent: Path) -> int:
    """WebDataset tar들에서 (key, caption) 추출 → manifest.jsonl."""
    n = 0
    with open(manifest_path, 'w') as out:
        for tar_path in sorted(tar_dir.glob('*.tar')):
            try:
                with tarfile.open(tar_path, 'r') as tf:
                    groups: dict[str, dict] = {}
                    for m in tf.getmembers():
                        if not m.isfile():
                            continue
                        key = m.name.split('.', 1)[0]
                        ext = m.name.split('.', 1)[1] if '.' in m.name else ''
                        groups.setdefault(key, {})[ext] = m
                    for key, parts in groups.items():
                        img_exts = [e for e in parts if e.lower() in ('jpg', 'jpeg', 'png', 'webp')]
                        txt = parts.get('txt')
                        if not img_exts or not txt:
                            continue
                        cap = tf.extractfile(txt).read().decode('utf-8', 'ignore').strip()
                        if not cap:
                            continue
                        rec = {
                            'key':        f'{dataset_name}_{tar_path.stem}_{key}',
                            'image_ref':  f'TAR::{tar_path.relative_to(root_parent)}::{key}.{img_exts[0]}',
                            'captions':   [cap],
                            'extra':      {},
                        }
                        out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        n += 1
            except Exception as e:
                print(f'  ! error reading {tar_path}: {e}')
    return n


def crawl_from_hf_parquet(
    repo_id: str,
    parquet_glob: str,
    url_col: str,
    caption_col: str,
    out_dir: Path,
    target_samples: int,
    dataset_name: str,
    image_size: int = 256,
    limit_parquet_files: int | None = None,
    processes: int = 4,
    threads: int = 32,
):
    """Full pipeline: HF parquet → URL TSV → img2dataset → manifest.jsonl"""
    out_dir = Path(out_dir)
    root_parent = out_dir.parent
    parquet_dir = out_dir / 'parquets'
    tar_dir     = out_dir / 'tars'
    tsv_path    = out_dir / 'url_list.parquet'
    manifest    = out_dir / 'manifest.jsonl'
    status      = out_dir / 'download_status.json'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. parquet
    if not tar_dir.exists() or not any(tar_dir.glob('*.tar')):
        parquets = _download_parquets(repo_id, parquet_glob, parquet_dir, limit_parquet_files)
        if not parquets:
            raise RuntimeError(f'no parquets found for {repo_id}/{parquet_glob}')
        # 2. URL list
        _, n_req = _build_url_list(parquets, url_col, caption_col, target_samples, tsv_path)
        # 3. crawl
        tar_dir.mkdir(exist_ok=True)
        _run_img2dataset(tsv_path, tar_dir, image_size=image_size,
                         processes=processes, threads=threads)
    else:
        print(f'  skip crawl (tars exist)')

    # 4. manifest
    n = _build_manifest(tar_dir, dataset_name, manifest, root_parent)
    status.write_text(json.dumps({'status': 'ok', 'n_records': n}, indent=2))
    print(f'[{dataset_name}] done: {n:,} records → {manifest}')
    return n
