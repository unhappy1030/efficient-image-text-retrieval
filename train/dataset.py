"""LPCVC Track1 lightweight dataset loader.

Reads `track1_datasets/splits/all_{split}.jsonl` (build_split.py 결과).
각 줄:
    {"key": ..., "dataset": ..., "image_path"|"image_ref": ..., "captions": [...]}

- image_path: data_root 기준 상대 경로 (flickr30k/images/XXX.jpg 등)
- image_ref:  "TAR::<rel>::<entry>" 형태. <rel>는 data_root 기준 tar 경로,
             <entry>는 tar 내부 경로.

성능 구조:
  - build_tar_index(): 최초 1회 모든 tar 헤더 스캔 → splits/tar_index.pkl 저장
  - 이후 실행은 pkl 로드로 즉시 시작 (헤더 재스캔 없음)
  - TarCache: raw file handle + 저장된 offset으로 직접 seek → O(1) 추출
  - ShardShuffleSampler: 배치 당 열어야 하는 tar 수 최소화
"""
import io
import json
import pickle
import random
import tarfile
from collections import OrderedDict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, Sampler


# ── Tar Index ──────────────────────────────────────────────────────────────────

def build_tar_index(data_root: str, jsonl_paths: list[str],
                    cache_path: str | None = None) -> dict:
    """
    모든 tar 파일의 member index를 빌드하고 디스크에 캐싱.
    반환: {abs_tar_path: {entry_name: (offset_data, size)}}

    최초 1회만 tarfile.getmembers() 호출 (수 분 소요 가능).
    이후 실행은 cache_path에서 즉시 로드.
    """
    if cache_path is None:
        cache_path = str(Path(data_root) / 'splits' / 'tar_index.pkl')

    if Path(cache_path).exists():
        print(f'[dataset] Loading tar index: {cache_path}')
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    print('[dataset] Building tar index (최초 1회, 수 분 소요)...')

    # JSONL에서 참조된 tar 경로 수집
    tar_paths: set[str] = set()
    for jsonl_path in jsonl_paths:
        with open(jsonl_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    ref = r.get('image_ref') or ''
                    if ref.startswith('TAR::'):
                        _, rel, _ = ref.split('::', 2)
                        tar_paths.add(str(Path(data_root) / rel))
                except Exception:
                    pass

    index: dict[str, dict[str, tuple[int, int]]] = {}
    sorted_paths = sorted(tar_paths)
    n = len(sorted_paths)
    for i, path in enumerate(sorted_paths):
        if i % 20 == 0:
            print(f'[dataset]   {i}/{n} tar files indexed...')
        try:
            with tarfile.open(path, 'r') as tf:
                index[path] = {m.name: (m.offset_data, m.size)
                               for m in tf.getmembers() if m.isfile()}
        except Exception as e:
            print(f'[dataset] Warning: {path}: {e}')

    with open(cache_path, 'wb') as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    total_entries = sum(len(v) for v in index.values())
    print(f'[dataset] Tar index saved: {cache_path}')
    print(f'[dataset]   {n} tar files, {total_entries:,} entries')
    return index


# ── TarCache ───────────────────────────────────────────────────────────────────

class TarCache:
    """Per-worker LRU of raw file handles.

    사전 빌드된 index({entry: (offset_data, size)})를 이용해
    tarfile 모듈 없이 직접 seek → read. O(1), 헤더 재스캔 없음.
    """

    def __init__(self, index: dict, max_open: int = 16):
        self._index = index          # 공유 읽기 전용
        self._handles: 'OrderedDict[str, object]' = OrderedDict()
        self._max_open = max_open

    def _get_handle(self, path: str):
        fh = self._handles.get(path)
        if fh is not None:
            self._handles.move_to_end(path)
            return fh
        fh = open(path, 'rb')
        self._handles[path] = fh
        while len(self._handles) > self._max_open:
            _, old = self._handles.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return fh

    def extract(self, path: str, entry: str) -> bytes:
        offset_data, size = self._index[path][entry]
        fh = self._get_handle(path)
        fh.seek(offset_data)
        return fh.read(size)


# ── Dataset ────────────────────────────────────────────────────────────────────

class LPCVCJsonlDataset(Dataset):
    """splits/all_{split}.jsonl 기반 flat Dataset."""

    def __init__(self, jsonl_path: str, data_root: str,
                 tar_index: dict | None = None,
                 transform=None, max_fallback: int = 5):
        self.data_root = Path(data_root)
        self.tar_index = tar_index or {}
        self.transform = transform
        self.max_fallback = max_fallback
        self.samples: list[tuple[str, list[str]]] = []

        with open(jsonl_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                caps = r.get('captions') or []
                if not caps:
                    continue
                ref = r.get('image_ref') or r.get('image_path')
                if not ref:
                    continue
                self.samples.append((ref, caps))

        self._tar_cache: TarCache | None = None  # lazy per-worker init

    def __len__(self) -> int:
        return len(self.samples)

    def _get_tar_cache(self) -> TarCache:
        if self._tar_cache is None:
            self._tar_cache = TarCache(self.tar_index)
        return self._tar_cache

    def _load_image(self, ref: str):
        try:
            if ref.startswith('TAR::'):
                _, rel, entry = ref.split('::', 2)
                abs_path = str(self.data_root / rel)
                data = self._get_tar_cache().extract(abs_path, entry)
                return Image.open(io.BytesIO(data)).convert('RGB')
            p = self.data_root / ref if not ref.startswith('/') else Path(ref)
            return Image.open(p).convert('RGB')
        except Exception:
            return None

    def __getitem__(self, idx):
        ref, caps = self.samples[idx]
        img = self._load_image(ref)
        tries = 0
        while img is None and tries < self.max_fallback:
            idx = (idx + 1) % len(self.samples)
            ref, caps = self.samples[idx]
            img = self._load_image(ref)
            tries += 1
        if img is None:
            img = Image.new('RGB', (224, 224), (0, 0, 0))
        if self.transform is not None:
            img = self.transform(img)
        return img, random.choice(caps)


# ── Sampler ────────────────────────────────────────────────────────────────────

class ShardShuffleSampler(Sampler):
    """Shard(tar파일) 단위로 묶어서 셔플 → 배치 당 열어야 하는 tar 수 최소화.

    동작:
      1. 전체 샘플을 tar 경로별로 그룹화
      2. epoch마다 shard 순서 셔플
      3. 각 shard 내 샘플 순서도 셔플
    set_epoch(epoch)을 매 epoch 시작 전에 호출.
    """

    def __init__(self, dataset: LPCVCJsonlDataset, seed: int = 42):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

        shard_map: dict[str, list[int]] = {}
        plain: list[int] = []
        for i, (ref, _) in enumerate(dataset.samples):
            if ref.startswith('TAR::'):
                _, rel, _ = ref.split('::', 2)
                shard_map.setdefault(rel, []).append(i)
            else:
                plain.append(i)
        self._shards = list(shard_map.values())
        self._plain = plain

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        shards = [s.copy() for s in self._shards]
        rng.shuffle(shards)
        indices: list[int] = []
        for shard in shards:
            rng.shuffle(shard)
            indices.extend(shard)
        plain = self._plain.copy()
        rng.shuffle(plain)
        indices.extend(plain)
        return iter(indices)

    def __len__(self) -> int:
        return len(self.dataset)


# ── Factory ────────────────────────────────────────────────────────────────────

def build_datasets(cfg, transform_train, transform_val):
    """train.py가 호출하는 factory.

    cfg keys:
        data_root       (str, required)
        train_jsonl     (str, optional)
        val_jsonl       (str, optional)
        tar_index_path  (str, optional): 기본 {data_root}/splits/tar_index.pkl
    """
    data_root = cfg['data_root']
    splits_dir = Path(data_root) / 'splits'
    train_jsonl = cfg.get('train_jsonl') or str(splits_dir / 'all_train.jsonl')
    val_jsonl   = cfg.get('val_jsonl')   or str(splits_dir / 'all_val.jsonl')
    cache_path  = cfg.get('tar_index_path') or str(splits_dir / 'tar_index.pkl')

    print(f'[dataset] data_root: {data_root}')
    print(f'[dataset] train: {train_jsonl}')
    print(f'[dataset] val:   {val_jsonl}')

    tar_index = build_tar_index(data_root, [train_jsonl, val_jsonl], cache_path)

    train = LPCVCJsonlDataset(train_jsonl, data_root,
                              tar_index=tar_index, transform=transform_train)
    val   = LPCVCJsonlDataset(val_jsonl,   data_root,
                              tar_index=tar_index, transform=transform_val)
    print(f'[dataset] train size: {len(train):,}  val size: {len(val):,}')
    return train, val
