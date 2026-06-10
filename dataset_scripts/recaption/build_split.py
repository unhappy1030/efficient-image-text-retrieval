"""재캡션 결과 + 원본 manifest 병합 → 데이터셋별 train/val JSONL 생성.

Input:
    track1_datasets/<ds>/manifest.jsonl          (원본 캡션)
    track1_datasets/<ds>/recaptions_rank*.jsonl  (Qwen3-VL 4 synthetic caps)

Output:
    track1_datasets/splits/<ds>/train.jsonl
    track1_datasets/splits/<ds>/val.jsonl
    track1_datasets/splits/all_train.jsonl       (union across datasets)
    track1_datasets/splits/all_val.jsonl

Record schema:
    {key, image_path?, image_ref?, captions: [...], dataset}

Val split: 1% per dataset (min 100, max 5000). nocaps/pascal50s는 전체 eval.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path('/home/unhappy1030/repo/Track1')
DATA_ROOT = REPO_ROOT / 'track1_datasets'
SPLITS_DIR = DATA_ROOT / 'splits'

DATASETS = [
    'flickr30k', 'docci', 'mscoco', 'visual_genome', 'nocaps', 'pascal50s',
    'cc3m', 'cc12m', 'redcaps', 'sbu', 'coyo700m', 'pixelprose', 'sa-1b',
]
EVAL_ONLY: set[str] = set()
SEED = 42
VAL_RATIO = 0.01
VAL_MIN = 100
VAL_MAX = 5000


def normalize(cap: str) -> str:
    c = str(cap).strip().lower()
    c = re.sub(r'\s+', ' ', c)
    c = c.rstrip('.').strip()
    return c


def load_recaps(ds_name: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in sorted((DATA_ROOT / ds_name).glob('recaptions_rank*.jsonl')):
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                out[r['key']] = [str(c).strip() for c in r.get('captions', []) if str(c).strip()]
    return out


def dedup(caps: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for c in caps:
        n = normalize(c)
        if not n or n in seen:
            continue
        seen.add(n)
        merged.append(c.strip().rstrip('.'))
    return merged


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    f_all_train = (SPLITS_DIR / 'all_train.jsonl').open('w')
    f_all_val = (SPLITS_DIR / 'all_val.jsonl').open('w')
    stats = []

    for ds_name in DATASETS:
        manifest = DATA_ROOT / ds_name / 'manifest.jsonl'
        if not manifest.exists():
            print(f'[{ds_name}] skip — no manifest')
            continue
        recaps = load_recaps(ds_name)
        records = []
        cap_counter = Counter()
        with open(manifest) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                # 원본 캡션은 품질 편차 때문에 사용 안 함 — recaption만 쓴다.
                syn = recaps.get(r['key'], [])
                caps = dedup(syn)
                if not caps:
                    continue
                cap_counter[len(caps)] += 1
                rec = {
                    'key':        r['key'],
                    'dataset':    ds_name,
                    'image_path': r.get('image_path'),
                    'image_ref':  r.get('image_ref'),
                    'captions':   caps,
                }
                records.append(rec)

        # Split
        rng = random.Random(SEED + hash(ds_name) % 10000)
        rng.shuffle(records)
        if ds_name in EVAL_ONLY:
            val_recs, train_recs = records, []
        else:
            n_val = max(VAL_MIN, int(len(records) * VAL_RATIO))
            n_val = min(n_val, VAL_MAX)
            val_recs = records[:n_val]
            train_recs = records[n_val:]

        ds_out = SPLITS_DIR / ds_name
        ds_out.mkdir(exist_ok=True)
        with open(ds_out / 'train.jsonl', 'w') as tf:
            for r in train_recs:
                line = json.dumps(r, ensure_ascii=False)
                tf.write(line + '\n')
                f_all_train.write(line + '\n')
        with open(ds_out / 'val.jsonl', 'w') as vf:
            for r in val_recs:
                line = json.dumps(r, ensure_ascii=False)
                vf.write(line + '\n')
                f_all_val.write(line + '\n')

        min_c = min(cap_counter) if cap_counter else 0
        max_c = max(cap_counter) if cap_counter else 0
        med_c = sorted(cap_counter.elements())[len(list(cap_counter.elements())) // 2] if cap_counter else 0
        stats.append((ds_name, len(records), len(train_recs), len(val_recs), min_c, med_c, max_c))
        print(f'[{ds_name}] total {len(records):,}  train {len(train_recs):,}  val {len(val_recs):,}  '
              f'caps/img: {min_c}/{med_c}/{max_c} (min/med/max)')

    f_all_train.close()
    f_all_val.close()
    total_train = sum(s[2] for s in stats)
    total_val = sum(s[3] for s in stats)
    print(f'\n{"Dataset":<18} {"Total":>10} {"Train":>10} {"Val":>8}  caps')
    for ds, tot, tr, va, mn, md, mx in stats:
        print(f'{ds:<18} {tot:>10,} {tr:>10,} {va:>8,}  {mn}/{md}/{mx}')
    print(f'{"TOTAL":<18} {sum(s[1] for s in stats):>10,} {total_train:>10,} {total_val:>8,}')


if __name__ == '__main__':
    main()
