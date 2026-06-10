"""
Fine-tuned best.pt → ONNX 변환 스크립트
Usage:
    python export_onnx.py --config configs/eva02.yaml
    python export_onnx.py --config configs/dfn.yaml
    python export_onnx.py --config configs/dfn_transformed.yaml
"""
import os
import argparse
import yaml
import torch
import open_clip


def _onnx_export(model, dummy_input, onnx_path, input_names, output_names, opset=17, use_training_mode=True):
    """Legacy ONNX exporter wrapper.

    PyTorch 2.9+의 dynamo exporter 기본값은 QNN DLC에서 2x 느린 그래프를 생성한다.
    ViT 계열: Legacy exporter(dynamo=False)에서 _native_multi_head_attention은 training=True 경로로
    우회할 수 있다 (eval mode에서만 fast-path 호출됨).
    training mode 내보내기 후 Dropout 노드를 후처리로 제거한다.
    ConvNeXt 등 CNN 계열: _native_multi_head_attention 없으므로 EVAL 모드로 직접 내보낸다.
    """
    import onnx
    from onnx import helper

    training_mode = torch.onnx.TrainingMode.TRAINING if use_training_mode else torch.onnx.TrainingMode.EVAL
    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        dynamo=False,
        training=training_mode,
        do_constant_folding=not use_training_mode,
    )

    # ── Dropout 노드 제거 (training mode 부산물) ──────────────
    proto = onnx.load(onnx_path)
    graph = proto.graph

    dropout_outputs = {}   # output_name → input_name (Dropout은 identity)
    keep_nodes = []
    for node in graph.node:
        if node.op_type == 'Dropout':
            # Dropout output[0] → 실제 입력(input[0])으로 매핑
            dropout_outputs[node.output[0]] = node.input[0]
        else:
            keep_nodes.append(node)

    if dropout_outputs:
        # 남은 노드들의 입력에서 Dropout output을 실제 입력으로 교체
        for node in keep_nodes:
            for i, inp in enumerate(node.input):
                if inp in dropout_outputs:
                    node.input[i] = dropout_outputs[inp]
        # graph output도 교체
        for out in graph.output:
            if out.name in dropout_outputs:
                out.name = dropout_outputs[out.name]

        del graph.node[:]
        graph.node.extend(keep_nodes)
        print(f"  Dropout 노드 {len(dropout_outputs)}개 제거 완료")

    onnx.save(proto, onnx_path)


class ImageEncoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.visual = model.visual

    def forward(self, images):
        return self.visual(images)


class TextEncoderWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, token_ids):
        return self.model.encode_text(token_ids)


def load_state_dict(ckpt_path: str) -> dict:
    """best.pt (state_dict) 와 last.pt (dict with 'model' key) 둘 다 처리."""
    raw = torch.load(ckpt_path, map_location='cpu')
    if isinstance(raw, dict) and 'model' in raw:
        return raw['model']
    return raw


def export(cfg, ckpt_path: str | None = None):
    model_name = cfg['model_name']
    pretrained  = cfg['pretrained']
    ckpt_dir    = cfg['checkpoint_dir']
    if ckpt_path is None:
        ckpt_path = os.path.join(ckpt_dir, 'best.pt')
    onnx_dir    = os.path.join(ckpt_dir, 'exported_onnx')
    os.makedirs(onnx_dir, exist_ok=True)

    # ── 모델 로드 ──────────────────────────────────────────
    print(f"Loading {model_name} ({pretrained})...")
    model_kwargs = cfg.get('model_kwargs', {})
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, **model_kwargs
    )
    model = model.to(torch.float32)

    # ── Fine-tuned 가중치 로드 ─────────────────────────────
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model.load_state_dict(load_state_dict(ckpt_path))
    print(f"Loaded fine-tuned weights from {ckpt_path}")
    model.eval()

    # ── 입력 크기 추론 ─────────────────────────────────────
    # preprocess 의 Resize / CenterCrop 에서 이미지 크기 추출
    img_size = 224
    for t in preprocess.transforms:
        if hasattr(t, 'size'):
            s = t.size
            img_size = s if isinstance(s, int) else s[0]
            break

    print(f"Image input size: {img_size}x{img_size}")

    # ── Image Encoder 내보내기 ─────────────────────────────
    image_encoder = ImageEncoderWrapper(model)
    image_encoder.eval()
    dummy_image = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    image_onnx_path = os.path.join(onnx_dir, 'image_encoder.onnx')

    use_training_mode = cfg.get('onnx_training_mode', True)
    print(f"ONNX export mode: {'TRAINING' if use_training_mode else 'EVAL'}")

    print("\nExporting Image Encoder...")
    _onnx_export(image_encoder, dummy_image, image_onnx_path,
                 input_names=['image'], output_names=['output_0'],
                 use_training_mode=use_training_mode)
    print(f"  → {image_onnx_path}")

    # ── Text Encoder 내보내기 ──────────────────────────────
    text_encoder = TextEncoderWrapper(model)
    text_encoder.eval()
    dummy_text = torch.zeros(1, 77, dtype=torch.int64)
    text_onnx_path = os.path.join(onnx_dir, 'text_encoder.onnx')

    print("\nExporting Text Encoder...")
    _onnx_export(text_encoder, dummy_text, text_onnx_path,
                 input_names=['text'], output_names=['output_0'],
                 use_training_mode=use_training_mode)
    print(f"  → {text_onnx_path}")

    print(f"\nDone! ONNX files saved to: {onnx_dir}")
    return onnx_dir, img_size


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to config yaml')
    parser.add_argument('--checkpoint', default=None,
                        help='Override checkpoint path (default: <checkpoint_dir>/best.pt)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    export(cfg, ckpt_path=args.checkpoint)
