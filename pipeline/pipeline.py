"""
Export → Compile → Profile → Leaderboard Inference 통합 파이프라인

Usage:
    python pipeline.py --config ../configs/b200_dfn2.yaml
    python pipeline.py --config ../configs/b200_dfn2.yaml --skip-export
    python pipeline.py --config ../configs/b200_dfn2.yaml --skip-compile
    python pipeline.py --config ../configs/b200_dfn2.yaml --checkpoint ../checkpoints/<run>/best.pt
    python pipeline.py --config ../configs/b200_dfn2.yaml --device "XR2 Gen 2 (Proxy)"
"""
import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.dirname(__file__))
import export_onnx
import compile_and_profile
import leaderboard_inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',        required=True,               help='Config yaml 경로')
    parser.add_argument('--checkpoint',    default=None,                help='체크포인트 경로 (기본: checkpoint_dir/best.pt)')
    parser.add_argument('--device',        default='XR2 Gen 2 (Proxy)', help='QAI Hub 타겟 디바이스')
    parser.add_argument('--skip-export',   action='store_true',         help='ONNX export 건너뛰기')
    parser.add_argument('--skip-compile',  action='store_true',         help='Compile 건너뛰기 (job_ids.yaml 이미 있을 때)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    job_prefix  = cfg.get('job_name') or os.path.basename(cfg['checkpoint_dir'])
    ids_path    = os.path.join(cfg['checkpoint_dir'], 'qai_hub_job_ids.yaml')
    result_dir  = os.path.join(cfg['checkpoint_dir'], 'inference_results')

    print(f"Pipeline config : {args.config}")
    print(f"QAI Hub job name: {job_prefix}-image / {job_prefix}-text")
    print(f"Device          : {args.device}")
    print()

    # ── Step 1: ONNX Export ───────────────────────────────
    if args.skip_export:
        print("[ Step 1 ] ONNX export 건너뜀")
    else:
        print("=" * 60)
        print("[ Step 1 ] ONNX Export")
        print("=" * 60)
        export_onnx.export(cfg, ckpt_path=args.checkpoint)

    # ── Step 2: Compile & Profile ─────────────────────────
    print()
    if args.skip_compile:
        print("[ Step 2 ] Compile 건너뜀")
        if not os.path.exists(ids_path):
            print(f"Error: {ids_path} not found. Run without --skip-compile first.")
            sys.exit(1)
    else:
        print("=" * 60)
        print("[ Step 2 ] QAI Hub Compile & Profile")
        print("=" * 60)
        compile_and_profile.main(cfg, args.device)

    # ── Step 3: Leaderboard Inference ─────────────────────
    print()
    print("=" * 60)
    print("[ Step 3 ] Leaderboard Inference & Recall@10")
    print("=" * 60)
    with open(ids_path) as f:
        ids = yaml.safe_load(f)
    leaderboard_inference.main(
        image_compiled_id=ids['image_compile_job_id'],
        text_compiled_id=ids['text_compile_job_id'],
        device_name=ids.get('device', args.device),
        job_prefix=job_prefix,
        out_dir=result_dir,
    )


if __name__ == '__main__':
    main()
