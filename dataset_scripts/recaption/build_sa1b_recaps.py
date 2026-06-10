"""SA-1B sa_000000 캡션 CSV → manifest.jsonl + recaptions_rank0.jsonl.

입력:
    track1_datasets/sa-1b/sa_000000_caption/image_to_txt.csv
    track1_datasets/sa-1b/sa_000000_caption/texts.csv

출력:
    track1_datasets/sa-1b/manifest.jsonl         (key, image_ref, empty captions)
    track1_datasets/sa-1b/recaptions_rank0.jsonl (key, captions=[8 lines])

key 포맷: `sa-1b_sa_<id>`  (e.g. sa-1b_sa_1)
image_ref: `TAR::sa-1b/sa_000000.tar::sa_<id>.jpg`
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

DATA = Path('/home/unhappy1030/repo/Track1/track1_datasets/sa-1b')
CAPS_DIR = DATA / 'sa_000000_caption'
TAR_NAME = 'sa_000000.tar'  # 업로드 완료 후 이 이름으로 rename 필요


def main():
    # txt_num -> text
    texts: dict[int, str] = {}
    with open(CAPS_DIR / 'texts.csv', encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            texts[int(row['txt_num'])] = row['txt'].strip()
    print(f'texts: {len(texts):,}')

    # image_name -> [txt_num, ...]
    img_to_nums: dict[str, list[int]] = defaultdict(list)
    with open(CAPS_DIR / 'image_to_txt.csv', encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            img_to_nums[row['image_name']].append(int(row['txt_num']))
    print(f'images: {len(img_to_nums):,}')

    manifest_path = DATA / 'manifest.jsonl'
    recaps_path = DATA / 'recaptions_rank0.jsonl'
    n_ok = 0
    n_missing = 0

    with open(manifest_path, 'w', encoding='utf-8') as mf, \
         open(recaps_path, 'w', encoding='utf-8') as rf:
        for img_name in sorted(img_to_nums.keys()):
            stem = Path(img_name).stem  # sa_1
            key = f'sa-1b_{stem}'
            caps = [texts[n] for n in img_to_nums[img_name] if n in texts]
            caps = [c.rstrip('.').strip() for c in caps if c.strip()]
            if not caps:
                n_missing += 1
                continue
            mf.write(json.dumps({
                'key':       key,
                # tar 내부 엔트리가 "./sa_X.jpg" 형태라 prefix 필요 (tarfile.getmember exact-match)
                'image_ref': f'TAR::sa-1b/{TAR_NAME}::./{img_name}',
                'captions':  [],
                'extra':     {},
            }, ensure_ascii=False) + '\n')
            rf.write(json.dumps({
                'key':      key,
                'captions': caps,
            }, ensure_ascii=False) + '\n')
            n_ok += 1

    cap_counts = [len(nums) for nums in img_to_nums.values()]
    print(f'wrote manifest: {n_ok:,} rows  ({n_missing} skipped)')
    print(f'caps/image: min={min(cap_counts)} max={max(cap_counts)} '
          f'avg={sum(cap_counts)/len(cap_counts):.1f}')
    print(f'→ {manifest_path}')
    print(f'→ {recaps_path}')


if __name__ == '__main__':
    main()
