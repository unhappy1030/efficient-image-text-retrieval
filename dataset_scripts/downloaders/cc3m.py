"""CC3M: google-research-datasets/conceptual_captions parquet → img2dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from common.img2dataset_crawl import crawl_from_hf_parquet


if __name__ == '__main__':
    crawl_from_hf_parquet(
        repo_id='google-research-datasets/conceptual_captions',
        parquet_glob='labeled/*.parquet',
        url_col='image_url',
        caption_col='caption',
        out_dir=Path('/home/unhappy1030/repo/Track1/track1_datasets/cc3m'),
        target_samples=300_000,
        dataset_name='cc3m',
        limit_parquet_files=1,  # 669K/parquet → 2× margin 충분
    )
