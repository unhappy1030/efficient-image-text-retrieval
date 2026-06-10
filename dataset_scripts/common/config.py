"""
22개 데이터셋의 다운로드/전처리 메타 설정.

목표: 소형은 Full, 나머지는 300K 균등 샘플링 → 총 ~340-400GB
SA-1B는 제외 (세분화 segmentation 전용, caption 부재)
"""

from pathlib import Path

# ── Global paths ──────────────────────────────────────────────────────
REPO_ROOT     = Path('/home/unhappy1030/repo/Track1')
DATA_ROOT     = REPO_ROOT / 'track1_datasets'
SPLITS_DIR    = DATA_ROOT / 'splits'
CAPTIONS_DIR  = DATA_ROOT / 'transformed_captions'
SCRIPT_ROOT   = REPO_ROOT / 'dataset_script'

# ── Global constants ──────────────────────────────────────────────────
SEED           = 42
VAL_RATIO      = 0.01      # 300K * 0.01 = 3K per dataset (full val ~60K)
IMAGE_SIZE     = 256       # resize 기준 (학습 시 224 crop)
JPEG_QUALITY   = 85
IO_TIMEOUT_SEC = 20
MAX_RETRIES    = 3


# ── Downloader types ─────────────────────────────────────────────────
#  'img2dataset' : parquet(url, caption) → img2dataset
#  'hf_tar'      : HF에 WebDataset tar 형태로 이미지 포함
#  'hf_small'    : HF에 이미지가 작은 parquet/폴더로 포함 (datasets lib 로드)
#  's3_direct'   : S3/GCS에서 tar/zip 직접 다운로드 (OpenImages, YFCC)
#  'custom'      : 아카이브 + 별도 caption (COCO, Flickr30k, VG)
# ─────────────────────────────────────────────────────────────────────

DATASETS_META = {
    # ── 소형 (Full download) ─────────────────────────────────────────
    'flickr30k': {
        'downloader': 'hf_small',
        'source':     'nlphuji/flickr30k',
        'target_samples': None,     # full
        'est_samples':    31_000,
        'est_size_gb':    2,
        'priority':       0,
        'category':       'image_caption',
        'note':           'ground-truth captions; 파인그레인드 평가 셋과 겹침 주의',
    },
    'docci': {
        'downloader': 'hf_small',
        'source':     'google/docci',
        'target_samples': None,
        'est_samples':    15_000,
        'est_size_gb':    1,
        'priority':       0,
        'category':       'image_caption',
        'note':           'gold 고품질 long caption',
    },
    'mscoco': {
        'downloader': 'custom',
        'source':     'http://images.cocodataset.org/zips/train2014.zip',
        'ann_source': 'http://images.cocodataset.org/annotations/annotations_trainval2014.zip',
        'target_samples': None,
        'est_samples':    118_000,
        'est_size_gb':    7,
        'priority':       0,
        'category':       'image_caption',
        'note':           'train2014 + captions_train2014.json',
    },
    'visual_genome': {
        'downloader': 'hf_small',
        'source':     'ranjaykrishna/visual_genome',
        'target_samples': None,
        'est_samples':    108_000,
        'est_size_gb':    6,
        'priority':       0,
        'category':       'image_caption',
        'note':           'region captions → object-level 세분화 학습',
    },
    'nocaps': {
        'downloader': 'custom',
        'source':     'lmms-lab/NoCaps',
        'target_samples': None,
        'est_samples':    4_500,
        'est_size_gb':    1,
        'priority':       0,
        'category':       'image_caption',
        'note':           'val only (test split has no caps); 10 caps/image. 평가용 셋 — train 시 제외 필요',
    },
    'pascal50s': {
        'downloader': 'custom',
        'source':     'ramavedantam/cider + VOC2008',
        'target_samples': None,
        'est_samples':    1_000,
        'est_size_gb':    1,
        'priority':       0,
        'category':       'image_caption',
        'note':           '1K Pascal VOC2008 images × 50 caps',
    },

    # ── 중형/대형 (300K 균등) ────────────────────────────────────────
    'cc3m': {
        'downloader': 'img2dataset',
        'source':     'google-research-datasets/conceptual_captions',
        'parquet_glob':   'labeled/*.parquet',
        'url_col':        'image_url',
        'caption_col':    'caption',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       1,
        'category':       'image_caption',
        'note':           '이미 일부 보유 (shard 0) — 재사용 가능',
    },
    'cc12m': {
        'downloader': 'hf_tar',
        'source':     'pixparse/cc12m-wds',
        'tar_glob':       'cc12m-train-*.tar',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       1,
        'category':       'image_caption',
        'note':           'WebDataset tar — 이미 일부 보유',
    },
    'redcaps': {
        'downloader': 'img2dataset',
        'source':     'kdexd/red_caps',
        'parquet_glob':   '*.parquet',
        'url_col':        'url',
        'caption_col':    'caption',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       2,
        'category':       'image_caption',
        'note':           'Reddit 이미지 — 도메인 다양성 큼',
    },
    'coyo700m': {
        'downloader': 'img2dataset',
        'source':     'kakaobrain/coyo-700m',
        'parquet_glob':   'data/*.parquet',
        'url_col':        'url',
        'caption_col':    'text',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       2,
        'category':       'image_caption',
        'note':           'large-scale URL list',
    },
    'sbu': {
        'downloader': 'img2dataset',
        'source':     'sbu_captions',
        'parquet_glob':   '*.parquet',
        'url_col':        'image_url',
        'caption_col':    'caption',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       2,
        'category':       'image_caption',
        'note':           'HF legacy dataset — 로드 방식 주의',
    },
    'laion_aesthetics': {
        'downloader': 'img2dataset',
        'source':     'laion/laion2B-en-aesthetic',
        'parquet_glob':   '*.parquet',
        'url_col':        'URL',
        'caption_col':    'TEXT',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       3,
        'category':       'image_caption',
        'note':           '미적 품질 높은 subset',
    },
    'laion_relaion_safe': {
        'downloader': 'img2dataset',
        'source':     'laion/relaion2B-en-research-safe',
        'parquet_glob':   '*.parquet',
        'url_col':        'url',
        'caption_col':    'caption',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       3,
        'category':       'image_caption',
        'note':           'LAION-5B 대체 (original 삭제, safe-filtered re-release)',
    },
    'yfcc100m': {
        'downloader': 's3_direct',
        'source':     'https://multimedia-commons.s3-us-west-2.amazonaws.com/',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       3,
        'category':       'image_caption',
        'note':           'AWS S3 — 메타(title/description) 조합 필요',
    },
    'openimages_v7': {
        'downloader': 's3_direct',
        'source':     'https://s3.amazonaws.com/open-images-dataset/tar/',
        'ann_source': 'https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       3,
        'category':       'image_caption',
        'note':           'bbox class label → "a photo of <class>" 합성 캡션',
    },

    # ── VLM synthetic captions ───────────────────────────────────────
    'pixelprose': {
        'downloader': 'hf_small',
        'source':     'tomg-group-umd/pixelprose',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       2,
        'category':       'vlm_caption',
        'note':           'Gemini long captions',
    },
    'sharegpt4v': {
        'downloader': 'hf_small',
        'source':     'Lin-Chen/ShareGPT4V',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       2,
        'category':       'vlm_caption',
        'note':           'GPT-4V captions (일부 SA-1B 이미지 참조 — 대체 소스 필요)',
    },
    'vecap': {
        'downloader': 's3_direct',
        'source':     'https://docs-assets.developer.apple.com/ml-research/datasets/veclip/',
        'target_samples': 300_000,
        'est_size_gb':    18,
        'priority':       3,
        'category':       'vlm_caption',
        'note':           'Apple VeCLIP re-caption — 공개 URL 확정 필요',
    },
}


# ── Summary helpers ───────────────────────────────────────────────────

def total_target_images() -> int:
    total = 0
    for meta in DATASETS_META.values():
        total += meta['target_samples'] or meta.get('est_samples', 0)
    return total


def total_target_size_gb() -> int:
    return sum(m['est_size_gb'] for m in DATASETS_META.values())


def by_priority():
    out: dict[int, list[str]] = {}
    for name, meta in DATASETS_META.items():
        out.setdefault(meta['priority'], []).append(name)
    return dict(sorted(out.items()))


if __name__ == '__main__':
    print(f'Total datasets : {len(DATASETS_META)}')
    print(f'Total target   : ~{total_target_images():,} images')
    print(f'Estimated size : ~{total_target_size_gb()} GB')
    print('\nBy priority:')
    for pri, names in by_priority().items():
        print(f'  P{pri}: {len(names):2d} — {", ".join(names)}')
