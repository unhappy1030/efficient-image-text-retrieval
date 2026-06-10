"""PixelProse (tomg-group-umd/pixelprose): parquet의 URL을 img2dataset으로 크롤."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from common.img2dataset_crawl import crawl_from_hf_parquet


if __name__ == '__main__':
    crawl_from_hf_parquet(
        repo_id='tomg-group-umd/pixelprose',
        parquet_glob='data/*.parquet',
        url_col='url',
        caption_col='vlm_caption',
        out_dir=Path('/home/unhappy1030/repo/Track1/track1_datasets/pixelprose'),
        target_samples=300_000,
        dataset_name='pixelprose',
        limit_parquet_files=1,  # 1 parquet = 906K rows, 충분
    )
