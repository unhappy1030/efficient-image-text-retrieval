"""COYO-700M: kakaobrain/coyo-700m parquet → img2dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from common.img2dataset_crawl import crawl_from_hf_parquet


if __name__ == '__main__':
    crawl_from_hf_parquet(
        repo_id='kakaobrain/coyo-700m',
        parquet_glob='data/part-*.parquet',
        url_col='url',
        caption_col='text',
        out_dir=Path('/home/unhappy1030/repo/Track1/track1_datasets/coyo700m'),
        target_samples=300_000,
        dataset_name='coyo700m',
        limit_parquet_files=1,  # 5.8M/parquet → 넘치게 충분
    )
