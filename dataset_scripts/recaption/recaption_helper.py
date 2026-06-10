"""GPU1 helper: rank0 남은 몫을 반대편에서부터 같이 처리.

rank1이 자기 몫 끝내고 종료한 뒤 GPU1이 놀고 있어서, rank0가 아직 안 건드린
데이터셋을 역순으로 처리한다. 각 데이터셋 진입 시 그 폴더의 모든
recaptions_rank*.jsonl을 읽어 done 스냅샷 → 중복 생성 방지.

사용:
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    CUDA_VISIBLE_DEVICES=1 python recaption_helper.py \\
        --datasets pixelprose coyo700m sbu redcaps cc12m --rank 2

출력: 각 데이터셋의 recaptions_rank{rank}.jsonl (기본 rank=2).
"""
import argparse
import json
import time

from tqdm import tqdm
from vllm import LLM, SamplingParams

from recaption import (
    DATA_ROOT, SYSTEM_PROMPT, make_user_prompt, parse_4_lines,
    load_image, image_to_b64,
)


def load_done_all(ds_dir) -> set[str]:
    done: set[str] = set()
    for p in ds_dir.glob('recaptions_rank*.jsonl'):
        with open(p) as f:
            for line in f:
                try:
                    done.add(json.loads(line)['key'])
                except Exception:
                    pass
    return done


def iter_remaining(manifest, done: set[str]):
    with open(manifest) as f:
        for line in f:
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


def process_dataset(ds_name: str, rank: int, llm: LLM,
                    sampling: SamplingParams, batch_size: int):
    ds_dir = DATA_ROOT / ds_name
    manifest = ds_dir / 'manifest.jsonl'
    if not manifest.exists():
        print(f'[helper] skip {ds_name} (no manifest)')
        return
    out_path = ds_dir / f'recaptions_rank{rank}.jsonl'
    done = load_done_all(ds_dir)
    total = sum(1 for _ in open(manifest))
    remaining = total - len(done)
    print(f'[helper] {ds_name}: total {total:,}, done-snapshot {len(done):,}, '
          f'my target ≈ {remaining:,}')

    tar_cache: dict = {}
    pending: list = []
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

    bar = tqdm(iter_remaining(manifest, done),
               total=remaining,
               desc=f'helper:{ds_name}', unit='img', smoothing=0.1)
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
    print(f'[helper] {ds_name} done: +{new_count:,} in {dt:.1f}min ({rate:.1f} img/s)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, default=2,
                    help='output file suffix (writes recaptions_rank{rank}.jsonl)')
    ap.add_argument('--datasets', nargs='+', required=True)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-tokens', type=int, default=160)
    ap.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    ap.add_argument('--max-model-len', type=int, default=2048)
    ap.add_argument('--gpu-mem', type=float, default=0.88)
    args = ap.parse_args()

    print(f'[helper rank{args.rank}] loading {args.model}')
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
        process_dataset(ds, args.rank, llm, sampling, args.batch_size)


if __name__ == '__main__':
    main()
