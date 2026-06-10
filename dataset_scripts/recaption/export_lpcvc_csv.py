"""Split JSONL → LPCVC Track1 샘플과 동일한 `img_list.csv` + `txt_list.csv` 쌍.

캡션을 normalize해서 동일 캡션은 하나의 text_id로 병합 (cross-image 공유 유지).

Usage:
    python export_lpcvc_csv.py track1_datasets/splits/all_val.jsonl \
        track1_datasets/splits/all_val_lpcvc/
"""
import argparse
import csv
import json
import re
from pathlib import Path


def normalize(cap: str) -> str:
    c = str(cap).strip().lower()
    c = re.sub(r'\s+', ' ', c)
    c = c.rstrip('.').strip()
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', type=Path, help='split JSONL path')
    ap.add_argument('out_dir', type=Path, help='output directory')
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_id: dict[str, int] = {}
    canon: dict[int, str] = {}
    img2ids: list[tuple[str, list[int]]] = []  # preserve input order

    with open(args.input) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = r['key']
            ids: list[int] = []
            for cap in r.get('captions', []):
                n = normalize(cap)
                if not n:
                    continue
                if n not in text_id:
                    tid = len(text_id) + 1
                    text_id[n] = tid
                    canon[tid] = str(cap).strip().rstrip('.')
                tid = text_id[n]
                if tid not in ids:
                    ids.append(tid)
            if ids:
                img2ids.append((key, ids))

    with open(args.out_dir / 'txt_list.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Text_nums', 'Unique_Texts'])
        for tid in sorted(canon):
            w.writerow([tid, canon[tid]])
    with open(args.out_dir / 'img_list.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Image_names', 'Text_nums'])
        for k, ids in img2ids:
            w.writerow([k, ';'.join(map(str, ids))])

    print(f'images : {len(img2ids):,}')
    print(f'unique : {len(canon):,} captions')
    print(f'avg    : {sum(len(v) for _, v in img2ids)/max(len(img2ids),1):.2f} caps/img')
    print(f'out    : {args.out_dir}')


if __name__ == '__main__':
    main()
