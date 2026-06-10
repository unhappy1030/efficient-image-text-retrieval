"""Qwen3-VL-8B 로 모든 데이터셋을 LPCVC 스타일 4-caption으로 재캡션.

2-GPU Data Parallel (각 GPU에 별도 모델 인스턴스):
    CUDA_VISIBLE_DEVICES=0 python recaption.py --rank 0 --world-size 2
    CUDA_VISIBLE_DEVICES=1 python recaption.py --rank 1 --world-size 2

manifest.jsonl 레코드 중 `idx % world_size == rank`만 처리.
각 rank는 `<dataset>/recaptions_rank{rank}.jsonl`에 append.

프롬프트: LPCVC Track1 sample dataset의 txt_list.csv 스타일을 모사.
출력: 이미지당 4줄의 짧은 discriminative 캡션.
"""
import argparse
import base64
import io
import json
import tarfile
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from vllm import LLM, SamplingParams

REPO_ROOT = Path('/home/unhappy1030/repo/Track1')
DATA_ROOT = REPO_ROOT / 'track1_datasets'

DATASETS = [
    'flickr30k', 'docci', 'mscoco', 'visual_genome', 'nocaps', 'pascal50s',
    'cc3m', 'cc12m', 'redcaps', 'sbu', 'coyo700m', 'pixelprose',
]

SYSTEM_PROMPT = (
    "You are a concise image captioning assistant for a fine-grained image-text retrieval "
    "benchmark (LPCVC Track 1). Given an image and (optionally) its original caption, "
    "generate exactly 4 short, discriminative visual descriptions (4-12 words each). "
    "Each description must target a DIFFERENT aspect, designed so the image can be "
    "distinguished from other visually similar images.\n\n"
    "Aspect assignment (one per line, in this order):\n"
    "  Line 1 — Main subject appearance: color, material, or shape\n"
    "  Line 2 — Action, pose, or state of the subject\n"
    "  Line 3 — Distinctive detail: visible text/logo, spatial position, or size comparison\n"
    "  Line 4 — Holistic scene / relational summary\n\n"
    "Style rules:\n"
    "  • Start with 'The [noun]' or '[Noun]'. Lowercase 'the' is also acceptable\n"
    "  • No period at the end\n"
    "  • 4-12 words per line\n"
    "  • If an aspect does not apply (e.g. no visible text), describe another "
    "    discriminative feature of the same category instead (never leave a line blank)\n"
    "  • Output exactly 4 lines of plain text — no numbering, no bullets, no prefixes"
)

FEW_SHOT_EXAMPLE = (
    "Example for an image of a red double-decker bus with closed roof on a city street:\n"
    "The red double-decker bus\n"
    "The double decker bus with closed roof\n"
    "The bus passing in front of a grey stone building\n"
    "A red city bus heading east on the street"
)


def make_user_prompt(original: str) -> str:
    body = FEW_SHOT_EXAMPLE + "\n\nNow for the current image:"
    if original and str(original).strip():
        return body + f'\nOriginal caption (may be noisy): "{str(original).strip()[:300]}"\n\nGenerate 4 discriminative descriptions.'
    return body + "\nGenerate 4 discriminative descriptions."


def parse_4_lines(text: str) -> list[str]:
    lines = [l.strip() for l in text.strip().split('\n')]
    out: list[str] = []
    for l in lines:
        if not l:
            continue
        for pfx in ('- ', '* ', '• '):
            if l.startswith(pfx):
                l = l[len(pfx):].strip()
        for pfx in ('1. ', '2. ', '3. ', '4. ', '1) ', '2) ', '3) ', '4) ',
                    '1: ', '2: ', '3: ', '4: ', 'Line 1: ', 'Line 2: ',
                    'Line 3: ', 'Line 4: '):
            if l.lower().startswith(pfx.lower()):
                l = l[len(pfx):].strip()
        l = l.strip('"\'')
        if l.endswith('.'):
            l = l[:-1].strip()
        if l and 2 <= len(l.split()) <= 20:
            out.append(l)
        if len(out) >= 4:
            break
    return out


def load_image(ref: str, tar_cache: dict) -> Image.Image | None:
    if ref.startswith('TAR::'):
        _, rel, entry = ref.split('::', 2)
        abs_path = str(DATA_ROOT / rel)
        try:
            if abs_path not in tar_cache:
                if len(tar_cache) >= 4:
                    old_key, old_tf = next(iter(tar_cache.items()))
                    try:
                        old_tf.close()
                    except Exception:
                        pass
                    del tar_cache[old_key]
                tar_cache[abs_path] = tarfile.open(abs_path, 'r')
            tf = tar_cache[abs_path]
            data = tf.extractfile(tf.getmember(entry)).read()
            return Image.open(io.BytesIO(data)).convert('RGB')
        except Exception:
            return None
    # direct path (relative to DATA_ROOT)
    p = DATA_ROOT / ref if not ref.startswith('/') else Path(ref)
    try:
        return Image.open(p).convert('RGB')
    except Exception:
        return None


def image_to_b64(img: Image.Image, max_side: int = 512) -> str:
    w, h = img.size
    if max(w, h) > max_side:
        if w >= h:
            img = img.resize((max_side, int(h * max_side / w)), Image.BICUBIC)
        else:
            img = img.resize((int(w * max_side / h), max_side), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def iter_manifest(manifest: Path, rank: int, world: int, done: set[str]):
    with open(manifest) as f:
        for idx, line in enumerate(f):
            if idx % world != rank:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = r['key']
            if key in done:
                continue
            caps = r.get('captions') or []
            orig = caps[0] if caps else ''
            ref = r.get('image_ref') or r.get('image_path') or ''
            if not ref:
                continue
            yield key, orig, ref


def process_dataset(ds_name: str, rank: int, world: int,
                    llm: LLM, sampling: SamplingParams, batch_size: int):
    manifest = DATA_ROOT / ds_name / 'manifest.jsonl'
    if not manifest.exists():
        print(f'[rank{rank}] skip {ds_name} (no manifest)')
        return
    out_path = DATA_ROOT / ds_name / f'recaptions_rank{rank}.jsonl'
    # Load done from ALL rank files (rank0/rank1/rank2/...). helper(rank2)가
    # 먼저 처리한 key도 스킵해야 함 — 같은 모델/프롬프트라 재생성은 낭비.
    done: set[str] = set()
    for rp in (DATA_ROOT / ds_name).glob('recaptions_rank*.jsonl'):
        with open(rp) as f:
            for line in f:
                try:
                    done.add(json.loads(line)['key'])
                except Exception:
                    pass
    total_lines = sum(1 for _ in open(manifest))
    my_total = (total_lines + world - rank - 1) // world
    print(f'[rank{rank}] {ds_name}: {total_lines:,} total, my share ≈ {my_total:,}, '
          f'already done {len(done):,}')

    tar_cache: dict = {}
    pending: list[tuple[str, str, Image.Image]] = []
    new_count = 0
    t0 = time.time()

    def flush():
        nonlocal new_count
        if not pending:
            return
        convs = []
        for _, orig, img in pending:
            b64 = image_to_b64(img)
            convs.append([
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': [
                    {'type': 'image_url',
                     'image_url': {'url': f'data:image/jpeg;base64,{b64}'}},
                    {'type': 'text', 'text': make_user_prompt(orig)},
                ]},
            ])
        outs = llm.chat(convs, sampling_params=sampling, use_tqdm=False)
        with open(out_path, 'a') as f:
            for (key, orig, _), o in zip(pending, outs):
                caps = parse_4_lines(o.outputs[0].text)
                if len(caps) < 3 and orig:
                    caps = caps + [orig.strip().rstrip('.')]
                f.write(json.dumps({'key': key, 'captions': caps},
                                    ensure_ascii=False) + '\n')
                new_count += 1
        pending.clear()

    bar = tqdm(iter_manifest(manifest, rank, world, done),
               total=my_total - len(done),
               desc=f'r{rank}:{ds_name}', unit='img', smoothing=0.1)
    for key, orig, ref in bar:
        img = load_image(ref, tar_cache)
        if img is None:
            continue
        pending.append((key, orig, img))
        if len(pending) >= batch_size:
            flush()
    flush()
    for tf in tar_cache.values():
        try:
            tf.close()
        except Exception:
            pass
    dt = (time.time() - t0) / 60
    rate = new_count / max(dt * 60, 1e-6)
    print(f'[rank{rank}] {ds_name} done: +{new_count:,} in {dt:.1f}min ({rate:.1f} img/s)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--world-size', type=int, default=2)
    ap.add_argument('--datasets', nargs='+', default=DATASETS,
                    help='Datasets to process (default: all)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-tokens', type=int, default=160)
    ap.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    ap.add_argument('--max-model-len', type=int, default=2048)
    ap.add_argument('--gpu-mem', type=float, default=0.88)
    args = ap.parse_args()

    print(f'[rank{args.rank}/{args.world_size}] loading {args.model}')
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        limit_mm_per_prompt={'image': 1},
        dtype='bfloat16',
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=True,
    )
    sampling = SamplingParams(
        temperature=0.3,
        top_p=0.95,
        max_tokens=args.max_tokens,
        repetition_penalty=1.05,
    )
    for ds in args.datasets:
        process_dataset(ds, args.rank, args.world_size, llm, sampling, args.batch_size)


if __name__ == '__main__':
    main()
