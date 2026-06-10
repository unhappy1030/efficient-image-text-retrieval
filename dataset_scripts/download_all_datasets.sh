#!/bin/bash
# =============================================================================
# Track1 전체 데이터셋 다운로드 스크립트
# 대상 경로: /home/unhappy1030/track1_dataset_full
# 총 예상 크기: ~141GB / ~1M 이미지 (20개 데이터셋, 각 최대 60K)
#
# 사용법:
#   bash download_all_datasets.sh              # 전체 실행
#   bash download_all_datasets.sh coco         # 특정 데이터셋만
#   bash download_all_datasets.sh manifest     # manifest만 재생성
# =============================================================================
set -euo pipefail

# ── 설정 ──────────────────────────────────────────────────────────────────────
BASE_DIR="${DATASET_DIR:-/path/to/track1_datasets}"  # 환경변수 DATASET_DIR 또는 직접 수정
N_SAMPLES=60000          # 데이터셋당 최대 샘플 수 (작은 데이터셋은 전체 사용)
NUM_WORKERS=8            # img2dataset / 다운로드 병렬 수
IMG_SIZE=256             # img2dataset 리사이즈 크기 (webdataset 출력시)
SEED=42

# ── 헬퍼 함수 ─────────────────────────────────────────────────────────────────
LOG_FILE="$BASE_DIR/download.log"
mkdir -p "$BASE_DIR"

log()        { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }
log_warn()   { echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠ $*" | tee -a "$LOG_FILE"; }
log_ok()     { echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ $*" | tee -a "$LOG_FILE"; }
check_done() { [ -f "$1/.done" ]; }
mark_done()  { touch "$1/.done"; }

run_section() {
    local name="$1"
    local dir="$BASE_DIR/$name"
    if check_done "$dir"; then
        log "[$name] 이미 완료됨, 건너뜀"
        return 0
    fi
    log "[$name] 시작..."
    mkdir -p "$dir/images"
}

# 의존성 설치
install_deps() {
    log "[준비] 의존성 설치 중..."
    pip install -q img2dataset huggingface_hub datasets pandas pyarrow Pillow tqdm
    log_ok "[준비] 완료"
}

# =============================================================================
# 1. MS COCO (train2014 에서 60K 샘플)
# =============================================================================
download_coco() {
    local dir="$BASE_DIR/coco"
    run_section "coco" || return 0

    log "[coco] train2014 다운로드 중... (약 13GB)"
    cd "$dir"

    if [ ! -d "train2014" ]; then
        wget -q -c "http://images.cocodataset.org/zips/train2014.zip" -O train2014.zip
        unzip -q train2014.zip && rm -f train2014.zip
    fi
    if [ ! -f "annotations/captions_train2014.json" ]; then
        wget -q -c "http://images.cocodataset.org/annotations/annotations_trainval2014.zip" -O ann.zip
        unzip -q ann.zip && rm -f ann.zip
    fi

    python3 - <<PYEOF
import json, random, shutil, os
from pathlib import Path

random.seed($SEED)
ann_path = "$dir/annotations/captions_train2014.json"
with open(ann_path) as f:
    coco = json.load(f)

# image_id → filename 매핑
id2file = {img['id']: img['file_name'] for img in coco['images']}
# image_id → 첫 번째 캡션
id2cap = {}
for ann in coco['annotations']:
    if ann['image_id'] not in id2cap:
        id2cap[ann['image_id']] = ann['caption']

pairs = [(id2file[iid], cap) for iid, cap in id2cap.items() if iid in id2file]
random.shuffle(pairs)
pairs = pairs[:$N_SAMPLES]

out_img_dir = Path("$dir/images")
out_img_dir.mkdir(exist_ok=True)
captions = {}
src_dir = Path("$dir/train2014")

for fname, cap in pairs:
    src = src_dir / fname
    dst = out_img_dir / fname
    if src.exists() and not dst.exists():
        shutil.copy2(src, dst)
    captions[fname] = cap

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)

print(f"COCO: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[coco] 완료"
}

# =============================================================================
# 2. Flickr30K (전체 31K)
# =============================================================================
download_flickr30k() {
    local dir="$BASE_DIR/flickr30k"
    run_section "flickr30k" || return 0

    log "[flickr30k] HuggingFace에서 다운로드 중..."
    python3 - <<PYEOF
import os, json, random
from pathlib import Path
from datasets import load_dataset
from PIL import Image

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

ds = load_dataset("nlphuji/flickr30k", split="test", trust_remote_code=True)
# Flickr30K: 31K 전체 사용
items = list(ds)
random.shuffle(items)

saved = 0
for item in items:
    fname = item.get('filename') or item.get('img_id', f'{saved}.jpg')
    if not str(fname).endswith('.jpg'):
        fname = f"{fname}.jpg"
    cap = item['caption'][0] if isinstance(item['caption'], list) else item['caption']
    img = item.get('image')
    if img is None:
        continue
    dst = out_dir / str(fname)
    if not dst.exists():
        img.save(dst, 'JPEG', quality=90)
    captions[str(fname)] = cap
    saved += 1

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"Flickr30K: {saved}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[flickr30k] 완료"
}

# =============================================================================
# 3. Visual Genome (Stanford에서 다운로드, 60K 샘플)
# =============================================================================
download_visual_genome() {
    local dir="$BASE_DIR/visual_genome"
    run_section "visual_genome" || return 0

    log "[visual_genome] 이미지 다운로드 중... (약 15GB, 시간 소요)"
    mkdir -p "$dir/raw"
    cd "$dir/raw"

    if [ ! -d "VG_100K" ]; then
        wget -q -c "https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip" -O vg1.zip
        unzip -q vg1.zip && rm -f vg1.zip
    fi
    if [ ! -d "VG_100K_2" ]; then
        wget -q -c "https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip" -O vg2.zip
        unzip -q vg2.zip && rm -f vg2.zip
    fi

    python3 - <<PYEOF
import json, random, shutil
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
raw_dir = Path("$dir/raw")
out_dir = Path("$dir/images")
out_dir.mkdir(exist_ok=True)

# HF에서 region descriptions 가져오기
ds = load_dataset("visual_genome", "region_descriptions_v1.2.0",
                  split="train", trust_remote_code=True)

captions = {}
id2cap = {}
for item in ds:
    img_id = item['image']['image_id']
    if img_id not in id2cap and item['regions']:
        id2cap[img_id] = item['regions'][0]['phrase']

img_ids = list(id2cap.keys())
random.shuffle(img_ids)
img_ids = img_ids[:$N_SAMPLES]

for img_id in img_ids:
    for subdir in ['VG_100K', 'VG_100K_2']:
        src = raw_dir / subdir / f"{img_id}.jpg"
        if src.exists():
            dst = out_dir / f"{img_id}.jpg"
            if not dst.exists():
                shutil.copy2(src, dst)
            captions[f"{img_id}.jpg"] = id2cap[img_id]
            break

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"Visual Genome: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[visual_genome] 완료"
}

# =============================================================================
# 4. WIT - Wikipedia Image Text (img2dataset, 60K)
# =============================================================================
download_wit() {
    local dir="$BASE_DIR/wit"
    run_section "wit" || return 0

    log "[wit] URL 목록 추출 중..."
    python3 - <<PYEOF
import random, pandas as pd
from datasets import load_dataset

random.seed($SEED)
ds = load_dataset("google/wit", split="train", streaming=True)

rows = []
for item in ds:
    if item.get('image_url') and item.get('caption_reference_description'):
        rows.append({
            'url': item['image_url'],
            'caption': item['caption_reference_description']
        })
    if len(rows) >= $N_SAMPLES * 2:  # 2배 수집 (dead link 고려)
        break

random.shuffle(rows)
rows = rows[:$N_SAMPLES]
df = pd.DataFrame(rows)
df.to_csv("$dir/urls.csv", index=False)
print(f"WIT: {len(df)}개 URL 추출")
PYEOF

    img2dataset \
        --url_list "$dir/urls.csv" \
        --input_format "csv" \
        --url_col "url" \
        --caption_col "caption" \
        --output_folder "$dir/images" \
        --output_format files \
        --image_size $IMG_SIZE \
        --resize_mode keep_ratio \
        --processes_count $NUM_WORKERS \
        --thread_count 64 \
        --enable_wandb false \
        --number_sample_per_shard 10000

    python3 - <<PYEOF
import os, json, glob
from pathlib import Path

img_dir = Path("$dir/images")
captions = {}
for cap_file in img_dir.rglob("*.txt"):
    img_file = cap_file.with_suffix(".jpg")
    if img_file.exists():
        rel = str(img_file.relative_to(img_dir))
        captions[rel] = cap_file.read_text().strip()

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"WIT: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[wit] 완료"
}

# =============================================================================
# 5. RedCaps - Reddit 이미지 (img2dataset, 60K)
# =============================================================================
download_redcaps() {
    local dir="$BASE_DIR/redcaps"
    run_section "redcaps" || return 0

    log "[redcaps] URL 목록 추출 중..."
    python3 - <<PYEOF
import random, pandas as pd
from datasets import load_dataset

random.seed($SEED)
ds = load_dataset("red_caps", split="train", streaming=True)

rows = []
for item in ds:
    if item.get('image_url') and item.get('caption'):
        rows.append({'url': item['image_url'], 'caption': item['caption']})
    if len(rows) >= $N_SAMPLES * 2:
        break

random.shuffle(rows)
rows = rows[:$N_SAMPLES]
df = pd.DataFrame(rows)
df.to_csv("$dir/urls.csv", index=False)
print(f"RedCaps: {len(df)}개 URL 추출")
PYEOF

    img2dataset \
        --url_list "$dir/urls.csv" \
        --input_format "csv" \
        --url_col "url" \
        --caption_col "caption" \
        --output_folder "$dir/images" \
        --output_format files \
        --image_size $IMG_SIZE \
        --resize_mode keep_ratio \
        --processes_count $NUM_WORKERS \
        --thread_count 64 \
        --enable_wandb false \
        --number_sample_per_shard 10000

    python3 - <<PYEOF
import json
from pathlib import Path

img_dir = Path("$dir/images")
captions = {}
for cap_file in img_dir.rglob("*.txt"):
    img_file = cap_file.with_suffix(".jpg")
    if img_file.exists():
        rel = str(img_file.relative_to(img_dir))
        captions[rel] = cap_file.read_text().strip()

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"RedCaps: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[redcaps] 완료"
}

# =============================================================================
# 6. nocaps (전체 ~15K, Open Images 기반)
# =============================================================================
download_nocaps() {
    local dir="$BASE_DIR/nocaps"
    run_section "nocaps" || return 0

    python3 - <<PYEOF
import json, random, os, urllib.request
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("HuggingFaceM4/NoCaps", split="validation", trust_remote_code=True)
    for item in ds:
        fname = f"{item['image_id']}.jpg"
        cap = item['annotations']['captions'][0] if item['annotations']['captions'] else None
        if cap is None:
            continue
        img = item.get('image')
        dst = out_dir / fname
        if img and not dst.exists():
            img.save(dst, 'JPEG', quality=90)
        if dst.exists():
            captions[fname] = cap
except Exception as e:
    print(f"nocaps HF 로드 실패: {e}")
    print("URL 방식으로 시도...")
    # Official nocaps validation annotations
    ann_url = "https://s3.amazonaws.com/nocaps/nocaps_val_4500_captions.json"
    ann_path = "$dir/nocaps_val.json"
    urllib.request.urlretrieve(ann_url, ann_path)
    # 이미지는 Open Images에서 별도 다운 필요 - 여기선 캡션만 저장
    with open(ann_path) as f:
        data = json.load(f)
    for ann in data['annotations']:
        captions[ann['image_id']] = ann['caption_tokens']

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"nocaps: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[nocaps] 완료"
}

# =============================================================================
# 7. TextCaps (전체 ~28K)
# =============================================================================
download_textcaps() {
    local dir="$BASE_DIR/textcaps"
    run_section "textcaps" || return 0

    python3 - <<PYEOF
import json, random, shutil
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("Multimodal-Fatima/TextCaps_train", split="train", trust_remote_code=True)
    items = list(ds)
    random.shuffle(items)
    for item in items[:$N_SAMPLES]:
        img = item.get('image')
        fname = f"{item.get('image_id', len(captions))}.jpg"
        cap = item.get('caption_str') or item.get('caption') or ''
        if img and cap:
            dst = out_dir / fname
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[fname] = cap
except Exception as e:
    print(f"TextCaps 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"TextCaps: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[textcaps] 완료"
}

# =============================================================================
# 8. SBU Captions (img2dataset, 60K)
# =============================================================================
download_sbu() {
    local dir="$BASE_DIR/sbu_captions"
    run_section "sbu_captions" || return 0

    python3 - <<PYEOF
import random, pandas as pd
from datasets import load_dataset

random.seed($SEED)
ds = load_dataset("sbu_captions", split="train", streaming=True)

rows = []
for item in ds:
    url = item.get('image_url') or item.get('image_urls')
    cap = item.get('caption')
    if url and cap:
        if isinstance(url, list): url = url[0]
        rows.append({'url': url, 'caption': cap})
    if len(rows) >= $N_SAMPLES * 2:
        break

random.shuffle(rows)
rows = rows[:$N_SAMPLES]
df = pd.DataFrame(rows)
df.to_csv("$dir/urls.csv", index=False)
print(f"SBU: {len(df)}개 URL 추출")
PYEOF

    img2dataset \
        --url_list "$dir/urls.csv" \
        --input_format "csv" \
        --url_col "url" \
        --caption_col "caption" \
        --output_folder "$dir/images" \
        --output_format files \
        --image_size $IMG_SIZE \
        --resize_mode keep_ratio \
        --processes_count $NUM_WORKERS \
        --thread_count 64 \
        --enable_wandb false

    python3 - <<PYEOF
import json
from pathlib import Path

img_dir = Path("$dir/images")
captions = {}
for cap_file in img_dir.rglob("*.txt"):
    img_file = cap_file.with_suffix(".jpg")
    if img_file.exists():
        rel = str(img_file.relative_to(img_dir))
        captions[rel] = cap_file.read_text().strip()

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"SBU Captions: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[sbu_captions] 완료"
}

# =============================================================================
# 9. CC3M (img2dataset, 60K, 2개 parquet 합산)
# =============================================================================
download_cc3m() {
    local dir="$BASE_DIR/cc3m"
    run_section "cc3m" || return 0

    python3 - <<PYEOF
import random, pandas as pd
from huggingface_hub import hf_hub_download
from pathlib import Path

random.seed($SEED)
meta_dir = Path("$dir/metadata")
meta_dir.mkdir(parents=True, exist_ok=True)

dfs = []
for shard in ['unlabeled/train-00000-of-00002.parquet',
              'unlabeled/train-00001-of-00002.parquet']:
    local = hf_hub_download(
        repo_id='google-research-datasets/conceptual_captions',
        repo_type='dataset', filename=shard, local_dir=str(meta_dir))
    df = pd.read_parquet(local, columns=['image_url', 'caption'])
    dfs.append(df)

df = pd.concat(dfs).rename(columns={'image_url': 'url'})
df = df.sample(frac=1, random_state=$SEED).head($N_SAMPLES)
df[['url', 'caption']].to_csv("$dir/urls.csv", index=False)
print(f"CC3M: {len(df)}개 URL 추출")
PYEOF

    img2dataset \
        --url_list "$dir/urls.csv" \
        --input_format "csv" \
        --url_col "url" \
        --caption_col "caption" \
        --output_folder "$dir/images" \
        --output_format files \
        --image_size $IMG_SIZE \
        --resize_mode keep_ratio \
        --processes_count $NUM_WORKERS \
        --thread_count 64 \
        --enable_wandb false

    python3 - <<PYEOF
import json
from pathlib import Path

captions = {}
for cap_file in Path("$dir/images").rglob("*.txt"):
    img_file = cap_file.with_suffix(".jpg")
    if img_file.exists():
        rel = str(img_file.relative_to(Path("$dir/images")))
        captions[rel] = cap_file.read_text().strip()

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"CC3M: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[cc3m] 완료"
}

# =============================================================================
# 10. CC12M (HuggingFace tar, 60K ≈ 11개 shard)
# =============================================================================
download_cc12m() {
    local dir="$BASE_DIR/cc12m"
    run_section "cc12m" || return 0

    # 60K / ~5500장/shard ≈ 11 shard
    N_SHARDS=11
    python3 - <<PYEOF
from huggingface_hub import hf_hub_download
import os, tarfile, json, random
from pathlib import Path

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
tar_dir = Path("$dir/tars")
tar_dir.mkdir(exist_ok=True)

captions = {}
n_shards = $N_SHARDS

for i in range(n_shards):
    fname = f"cc12m-train-{i:04d}.tar"
    local = hf_hub_download(
        repo_id='pixparse/cc12m-wds', repo_type='dataset',
        filename=fname, local_dir=str(tar_dir))
    with tarfile.open(local, 'r') as tf:
        members = {m.name: m for m in tf.getmembers()}
        jpg_members = [m for m in tf.getmembers() if m.name.endswith('.jpg')]
        for jpg_m in jpg_members:
            key = jpg_m.name.rsplit('.', 1)[0]
            txt_name = f"{key}.txt"
            if txt_name not in members:
                continue
            img_out = out_dir / jpg_m.name
            if not img_out.exists():
                f_img = tf.extractfile(jpg_m)
                img_out.write_bytes(f_img.read())
            f_txt = tf.extractfile(members[txt_name])
            captions[jpg_m.name] = f_txt.read().decode('utf-8').strip()
    print(f"  shard {i:04d}: {len(captions)}개 누적")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"CC12M: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[cc12m] 완료"
}

# =============================================================================
# 11. DOCCI - Dense Captions (전체 ~15K)
# =============================================================================
download_docci() {
    local dir="$BASE_DIR/docci"
    run_section "docci" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

ds = load_dataset("google/docci", split="train", trust_remote_code=True)
items = list(ds)
random.shuffle(items)

for item in items[:$N_SAMPLES]:
    key = item.get('example_id') or item.get('image_id') or str(len(captions))
    fname = f"{key}.jpg"
    cap = item.get('description') or item.get('caption') or ''
    img = item.get('image')
    if img and cap:
        dst = out_dir / fname
        if not dst.exists():
            img.save(dst, 'JPEG', quality=90)
        captions[fname] = cap

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"DOCCI: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[docci] 완료"
}

# =============================================================================
# 12. Open Images V7 (60K)
# =============================================================================
download_open_images() {
    local dir="$BASE_DIR/open_images"
    run_section "open_images" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    # Open Images V7 localized narratives (캡션 포함)
    ds = load_dataset("google/open_images_v7", "localized_narratives",
                      split="train", streaming=True, trust_remote_code=True)
    for item in ds:
        img = item.get('image')
        cap = item.get('caption') or ''
        img_id = item.get('image_id') or str(len(captions))
        fname = f"{img_id}.jpg"
        if img and cap:
            dst = out_dir / fname
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[fname] = cap
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"Open Images 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"Open Images: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[open_images] 완료"
}

# =============================================================================
# 13. VizWiz (전체 ~32K, 접근성 실사 이미지)
# =============================================================================
download_vizwiz() {
    local dir="$BASE_DIR/vizwiz"
    run_section "vizwiz" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("Multimodal-Fatima/VizWiz_train", split="train", trust_remote_code=True)
    items = list(ds)
    random.shuffle(items)
    for item in items[:$N_SAMPLES]:
        img = item.get('image')
        cap_list = item.get('answers') or item.get('caption')
        if isinstance(cap_list, list): cap = cap_list[0] if cap_list else ''
        else: cap = cap_list or ''
        fname = item.get('image_id') or f"{len(captions)}.jpg"
        if not str(fname).endswith('.jpg'): fname = f"{fname}.jpg"
        if img and cap:
            dst = out_dir / str(fname)
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[str(fname)] = str(cap)
except Exception as e:
    print(f"VizWiz 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"VizWiz: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[vizwiz] 완료"
}

# =============================================================================
# 14. RSVQA - 위성/항공 이미지 (60K)
# =============================================================================
download_rsvqa() {
    local dir="$BASE_DIR/rsvqa"
    run_section "rsvqa" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    for split_name in ['train', 'validation']:
        ds = load_dataset("Multimodal-Fatima/RSVQA_LR_train",
                          split=split_name, trust_remote_code=True)
        for item in ds:
            img = item.get('image')
            question = item.get('question') or ''
            answer = item.get('answer') or ''
            cap = f"{question} {answer}".strip() if question else answer
            img_id = item.get('img_id') or str(len(captions))
            fname = f"{img_id}.jpg"
            if img and cap:
                dst = out_dir / fname
                if not dst.exists():
                    img.save(dst, 'JPEG', quality=90)
                captions[fname] = cap
            if len(captions) >= $N_SAMPLES:
                break
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"RSVQA 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"RSVQA: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[rsvqa] 완료"
}

# =============================================================================
# 15. LAION-aesthetics (img2dataset, 60K)
# =============================================================================
download_laion_aes() {
    local dir="$BASE_DIR/laion_aesthetics"
    run_section "laion_aesthetics" || return 0

    python3 - <<PYEOF
import random, pandas as pd
from datasets import load_dataset

random.seed($SEED)
# laion-aesthetics-v2 (aesthetic score >= 6.0 필터)
ds = load_dataset("laion/laion-aesthetics-v2", split="train", streaming=True)

rows = []
for item in ds:
    if item.get('url') and item.get('caption') and float(item.get('aesthetic_score', 0)) >= 6.0:
        rows.append({'url': item['url'], 'caption': item['caption']})
    if len(rows) >= $N_SAMPLES * 2:
        break

random.shuffle(rows)
rows = rows[:$N_SAMPLES]
df = pd.DataFrame(rows)
df.to_csv("$dir/urls.csv", index=False)
print(f"LAION-aesthetics: {len(df)}개 URL 추출")
PYEOF

    img2dataset \
        --url_list "$dir/urls.csv" \
        --input_format "csv" \
        --url_col "url" \
        --caption_col "caption" \
        --output_folder "$dir/images" \
        --output_format files \
        --image_size $IMG_SIZE \
        --resize_mode keep_ratio \
        --processes_count $NUM_WORKERS \
        --thread_count 64 \
        --enable_wandb false

    python3 - <<PYEOF
import json
from pathlib import Path

captions = {}
for cap_file in Path("$dir/images").rglob("*.txt"):
    img_file = cap_file.with_suffix(".jpg")
    if img_file.exists():
        rel = str(img_file.relative_to(Path("$dir/images")))
        captions[rel] = cap_file.read_text().strip()

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"LAION-aesthetics: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[laion_aesthetics] 완료"
}

# =============================================================================
# 16. Food101 (60K)
# =============================================================================
download_food101() {
    local dir="$BASE_DIR/food101"
    run_section "food101" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

ds = load_dataset("ethz/food101", split="train", trust_remote_code=True)
items = list(ds)
random.shuffle(items)

for item in items[:$N_SAMPLES]:
    label = item['label']
    # label → class name
    label_name = ds.features['label'].int2str(label).replace('_', ' ')
    cap = f"A photo of {label_name}"
    fname = f"{len(captions):06d}.jpg"
    img = item.get('image')
    if img:
        dst = out_dir / fname
        if not dst.exists():
            img.save(dst, 'JPEG', quality=90)
        captions[fname] = cap

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"Food101: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[food101] 완료"
}

# =============================================================================
# 17. Places365 (60K, 장소/장면)
# =============================================================================
download_places365() {
    local dir="$BASE_DIR/places365"
    run_section "places365" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("benjaminbeilharz/places365_standard", split="train",
                      streaming=True, trust_remote_code=True)
    for item in ds:
        img = item.get('image')
        label = item.get('label', '')
        # label이 숫자면 class 이름으로 변환
        if isinstance(label, int):
            # places365 label name mapping 없으면 숫자 사용
            cap = f"A photo of a place, category {label}"
        else:
            cap = f"A photo of {str(label).replace('_', ' ')}"
        fname = f"{len(captions):06d}.jpg"
        if img:
            dst = out_dir / fname
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[fname] = cap
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"Places365 로드 실패: {e}")
    print("건너뜀")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"Places365: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[places365] 완료"
}

# =============================================================================
# 18. iNaturalist (60K, 동식물)
# =============================================================================
download_inaturalist() {
    local dir="$BASE_DIR/inaturalist"
    run_section "inaturalist" || return 0

    python3 - <<PYEOF
import json, random
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("mikehemberger/plantclef2024", split="train",
                      streaming=True, trust_remote_code=True)
    for item in ds:
        img = item.get('image')
        species = item.get('species') or item.get('label') or ''
        cap = f"A photo of {str(species).replace('_', ' ')}" if species else "A photo of a plant"
        fname = f"{len(captions):06d}.jpg"
        if img:
            dst = out_dir / fname
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[fname] = cap
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"iNaturalist (plantclef) 실패: {e}, inat2021 시도...")
    try:
        ds = load_dataset("ylecun/inat2021", split="train",
                          streaming=True, trust_remote_code=True)
        for item in ds:
            img = item.get('image')
            label = item.get('label', '')
            cap = f"A photo of {str(label).replace('_', ' ')}"
            fname = f"{len(captions):06d}.jpg"
            if img:
                dst = out_dir / fname
                if not dst.exists():
                    img.save(dst, 'JPEG', quality=90)
                captions[fname] = cap
            if len(captions) >= $N_SAMPLES:
                break
    except Exception as e2:
        print(f"iNaturalist 모두 실패: {e2}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"iNaturalist: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[inaturalist] 완료"
}

# =============================================================================
# 19. GQA - 장면 이해 QA (VG 이미지 재활용, 60K)
# =============================================================================
download_gqa() {
    local dir="$BASE_DIR/gqa"
    run_section "gqa" || return 0

    # VG 이미지가 없으면 먼저 다운로드
    if [ ! -d "$BASE_DIR/visual_genome/raw/VG_100K" ]; then
        log_warn "[gqa] Visual Genome 이미지 필요. VG 먼저 다운로드하세요."
        return 1
    fi

    python3 - <<PYEOF
import json, random, shutil
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
vg_dirs = [
    Path("$BASE_DIR/visual_genome/raw/VG_100K"),
    Path("$BASE_DIR/visual_genome/raw/VG_100K_2"),
]
captions = {}

try:
    ds = load_dataset("lmms-lab/GQA", split="train",
                      streaming=True, trust_remote_code=True)
    for item in ds:
        img_id = item.get('imageId') or item.get('image_id')
        question = item.get('question', '')
        answer = item.get('answer', '')
        cap = f"{question} {answer}".strip()
        fname = f"{img_id}.jpg"
        dst = out_dir / fname
        if not dst.exists():
            for vg_dir in vg_dirs:
                src = vg_dir / f"{img_id}.jpg"
                if src.exists():
                    shutil.copy2(src, dst)
                    break
        if dst.exists() and cap:
            captions[fname] = cap
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"GQA 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"GQA: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[gqa] 완료"
}

# =============================================================================
# 20. ShareGPT4V (60K, GPT-4V 고품질 캡션)
# =============================================================================
download_sharegpt4v() {
    local dir="$BASE_DIR/sharegpt4v"
    run_section "sharegpt4v" || return 0

    python3 - <<PYEOF
import json, random, shutil
from pathlib import Path
from datasets import load_dataset

random.seed($SEED)
out_dir = Path("$dir/images")
out_dir.mkdir(parents=True, exist_ok=True)
captions = {}

try:
    ds = load_dataset("Lin-Chen/ShareGPT4V", split="train",
                      streaming=True, trust_remote_code=True)
    for item in ds:
        img = item.get('image')
        # conversations: [{"from":"human","value":"..."}, {"from":"gpt","value":"..."}]
        convs = item.get('conversations') or []
        cap = ''
        for c in convs:
            if c.get('from') == 'gpt':
                cap = c.get('value', '')
                break
        fname = f"{len(captions):06d}.jpg"
        if img and cap:
            dst = out_dir / fname
            if not dst.exists():
                img.save(dst, 'JPEG', quality=90)
            captions[fname] = cap[:300]  # 너무 긴 캡션 truncate
        if len(captions) >= $N_SAMPLES:
            break
except Exception as e:
    print(f"ShareGPT4V 로드 실패: {e}")

with open("$dir/captions.json", "w") as f:
    json.dump(captions, f, ensure_ascii=False)
print(f"ShareGPT4V: {len(captions)}개 저장 완료")
PYEOF

    mark_done "$dir"
    log_ok "[sharegpt4v] 완료"
}

# =============================================================================
# MANIFEST 생성 (전체 데이터셋 통합)
# =============================================================================
generate_manifest() {
    log "[manifest] 전체 manifest 생성 중..."
    python3 - <<PYEOF
import json, csv, random, os
from pathlib import Path

random.seed($SEED)
BASE = Path("$BASE_DIR")
VAL_RATIO = 0.02  # 각 데이터셋의 2%를 val로

datasets = [
    'coco', 'flickr30k', 'visual_genome', 'wit', 'redcaps',
    'nocaps', 'textcaps', 'sbu_captions', 'cc3m', 'cc12m',
    'docci', 'open_images', 'vizwiz', 'rsvqa', 'laion_aesthetics',
    'food101', 'places365', 'inaturalist', 'gqa', 'sharegpt4v',
]

rows = []
for dataset in datasets:
    cap_file = BASE / dataset / 'captions.json'
    if not cap_file.exists():
        print(f"  ⚠ {dataset}: captions.json 없음, 건너뜀")
        continue

    with open(cap_file) as f:
        caps = json.load(f)

    keys = list(caps.keys())
    random.shuffle(keys)
    n_val = max(1, int(len(keys) * VAL_RATIO))

    for i, fname in enumerate(keys):
        img_path = BASE / dataset / 'images' / fname
        # img2dataset는 중첩 디렉토리 구조일 수 있음
        if not img_path.exists():
            # 재귀 검색
            matches = list((BASE / dataset / 'images').rglob(fname.split('/')[-1]))
            img_path = matches[0] if matches else img_path

        split = 'val' if i < n_val else 'train'
        rows.append({
            'dataset': dataset,
            'image_path': str(img_path),
            'caption': caps[fname],
            'split': split,
        })

    print(f"  {dataset}: {len(keys)}개 (val {n_val})")

# CSV 저장
manifest_path = BASE / 'manifest.csv'
with open(manifest_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['dataset', 'image_path', 'caption', 'split'])
    writer.writeheader()
    writer.writerows(rows)

total = len(rows)
n_train = sum(1 for r in rows if r['split'] == 'train')
n_val = total - n_train
print(f"\nmanifest 저장: {manifest_path}")
print(f"  총 {total:,}개  (train {n_train:,} / val {n_val:,})")
PYEOF

    log_ok "[manifest] 완료 → $BASE_DIR/manifest.csv"
}

# =============================================================================
# MAIN
# =============================================================================
main() {
    install_deps

    local target="${1:-all}"

    run_dataset() {
        local name="$1"
        local fn="$2"
        if [ "$target" = "all" ] || [ "$target" = "$name" ]; then
            $fn || log_warn "[$name] 실패 (건너뜀)"
        fi
    }

    run_dataset "coco"             download_coco
    run_dataset "flickr30k"        download_flickr30k
    run_dataset "visual_genome"    download_visual_genome
    run_dataset "wit"              download_wit
    run_dataset "redcaps"          download_redcaps
    run_dataset "nocaps"           download_nocaps
    run_dataset "textcaps"         download_textcaps
    run_dataset "sbu_captions"     download_sbu
    run_dataset "cc3m"             download_cc3m
    run_dataset "cc12m"            download_cc12m
    run_dataset "docci"            download_docci
    run_dataset "open_images"      download_open_images
    run_dataset "vizwiz"           download_vizwiz
    run_dataset "rsvqa"            download_rsvqa
    run_dataset "laion_aesthetics" download_laion_aes
    run_dataset "food101"          download_food101
    run_dataset "places365"        download_places365
    run_dataset "inaturalist"      download_inaturalist
    run_dataset "gqa"              download_gqa
    run_dataset "sharegpt4v"       download_sharegpt4v

    if [ "$target" = "all" ] || [ "$target" = "manifest" ]; then
        generate_manifest
    fi

    log "=============================="
    log "모든 작업 완료!"
    log "Manifest: $BASE_DIR/manifest.csv"
    log "=============================="
}

main "${1:-all}"
