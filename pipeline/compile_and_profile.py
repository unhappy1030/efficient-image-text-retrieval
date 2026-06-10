"""
ONNX → QAI Hub 컴파일 + 프로파일링 스크립트
export_onnx.py 를 먼저 실행해서 ONNX 파일을 생성한 뒤 실행하세요.

Usage:
    python compile_and_profile.py --config configs/eva02.yaml [--device "XR2 Gen 2 (Proxy)"]
    python compile_and_profile.py --config configs/dfn.yaml
    python compile_and_profile.py --config configs/dfn_transformed.yaml
"""
import os
import sys
import argparse
import yaml
import onnx
import qai_hub


def compile_model(onnx_model, device, input_specs, name):
    job = qai_hub.submit_compile_job(
        model=onnx_model,
        device=device,
        input_specs=input_specs,
        options='--target_runtime qnn_dlc --truncate_64bit_io',
        name=name,
    )
    return job


def run_profile(target_model, device):
    job = qai_hub.submit_profile_job(
        model=target_model,
        device=device,
        options='--max_profiler_iterations 100',
    )
    return job


def main(cfg, device_name):
    ckpt_dir    = cfg['checkpoint_dir']
    # job 이름: config의 job_name 우선, 없으면 checkpoint 디렉토리 이름 사용
    job_prefix  = cfg.get('job_name') or os.path.basename(ckpt_dir)
    onnx_dir    = os.path.join(ckpt_dir, 'exported_onnx')

    image_onnx_path = os.path.join(onnx_dir, 'image_encoder.onnx')
    text_onnx_path  = os.path.join(onnx_dir, 'text_encoder.onnx')

    for p in [image_onnx_path, text_onnx_path]:
        if not os.path.exists(p):
            print(f"Error: {p} not found. Run export_onnx.py first.")
            sys.exit(1)

    # ── ONNX 로드 & 검증 ──────────────────────────────────
    print(f"Loading {image_onnx_path}...")
    onnx_img = onnx.load(image_onnx_path)
    try:
        onnx.checker.check_model(onnx_img)
        print("  Image ONNX valid ✅")
    except onnx.checker.ValidationError as e:
        print(f"  Image ONNX invalid ❌\n  {e}")

    print(f"Loading {text_onnx_path}...")
    onnx_txt = onnx.load(text_onnx_path)
    try:
        onnx.checker.check_model(onnx_txt)
        print("  Text ONNX valid ✅")
    except onnx.checker.ValidationError as e:
        print(f"  Text ONNX invalid ❌\n  {e}")

    device = qai_hub.Device(device_name)

    # ── 컴파일 잡 제출 ─────────────────────────────────────
    print(f"\nSubmitting compile jobs to QAI Hub (device: {device_name})...")
    img_compile_job = compile_model(
        onnx_model=onnx_img,
        device=device,
        input_specs={'image': (1, 3, 224, 224)},
        name=f'{job_prefix}-image',
    )
    txt_compile_job = compile_model(
        onnx_model=onnx_txt,
        device=device,
        input_specs={'text': ((1, 77), 'int64')},
        name=f'{job_prefix}-text',
    )
    print(f"  Image compile job ID : {img_compile_job.job_id}")
    print(f"  Text  compile job ID : {txt_compile_job.job_id}")

    # ── 컴파일 완료 대기 ───────────────────────────────────
    print("\nWaiting for compile jobs to finish...")
    img_compile_job.wait()
    txt_compile_job.wait()

    img_status = img_compile_job.get_status()
    txt_status = txt_compile_job.get_status()
    print(f"  Image compile: {img_status.symbol} {img_status.message}")
    print(f"  Text  compile: {txt_status.symbol} {txt_status.message}")

    if not img_compile_job.get_target_model() or not txt_compile_job.get_target_model():
        print("Compile failed. Check QAI Hub dashboard.")
        sys.exit(1)

    # ── job_id 저장 (inference 에서 재사용) ───────────────
    ids_path = os.path.join(ckpt_dir, 'qai_hub_job_ids.yaml')
    with open(ids_path, 'w') as f:
        yaml.dump({
            'image_compile_job_id': img_compile_job.job_id,
            'text_compile_job_id':  txt_compile_job.job_id,
            'device':               device_name,
        }, f)
    print(f"\nJob IDs saved to: {ids_path}")

    # ── 프로파일링 잡 제출 ─────────────────────────────────
    print("\nSubmitting profile jobs...")
    img_profile_job = run_profile(img_compile_job.get_target_model(), device)
    txt_profile_job = run_profile(txt_compile_job.get_target_model(), device)
    print(f"  Image profile job ID : {img_profile_job.job_id}")
    print(f"  Text  profile job ID : {txt_profile_job.job_id}")

    print("\nAll jobs submitted. Check results on the QAI Hub dashboard.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to config yaml')
    parser.add_argument('--device', default='XR2 Gen 2 (Proxy)',
                        help='QAI Hub target device name')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, args.device)
