# Efficient Image-to-Text Retrieval for Edge Devices

**Students:** Lee Hyangwoo, Lee Ulim

## Summary

This project tackles efficient image-to-text retrieval on edge devices, 
inspired by Track 1 of the 2026 IEEE Low-Power Computer Vision Challenge 
(LPCVC). The goal is to build a CLIP-style vision-language model that 
generates aligned image and text embeddings while remaining lightweight 
enough to run on mobile or AI PC hardware. We chose this topic because 
most state-of-the-art vision-language models are too large for real-world 
edge deployment, and the trade-off between retrieval accuracy and 
inference latency is an open and practical problem.

In our report, we will (1) implement a baseline CLIP-like model and 
evaluate it on a standard image-text retrieval benchmark, (2) apply 
efficiency techniques such as knowledge distillation, quantization, 
or smaller backbone substitution to reduce model size and latency, and 
(3) compare the resulting models in terms of Recall@10 and inference 
time. We will analyze the accuracy-latency trade-off and discuss which 
techniques are most effective for compressing vision-language models 
without significantly hurting retrieval quality. The final deliverable 
will include experiment results, ablation studies, and a short 
discussion of practical implications for on-device retrieval.

---

## Repository Structure

```
efficient-image-text-retrieval/
├── train/                          # Training scripts
│   ├── train_onecycle.py           # Stage-1 training with OneCycleLR — primary script for B200
│   ├── train_finetune.py           # Stage-2 fine-tuning (loads checkpoint + per-epoch sample eval)
│   ├── dataset.py                  # JSONL dataloader with tar cache and ShardShuffleSampler
│   └── transform_captions.py       # Caption augmentation / diversification script
│
├── configs/                        # Training configuration files
│   ├── b200_dfn2.yaml              # Stage-1: full dataset, lr=2e-5 (recommended)
│   ├── b200_dfn2_2.yaml            # Stage-1: full dataset, lr=2e-6 (conservative)
│   └── finetune_vg_docci.yaml      # Stage-2: VG+DOCCI specialization — reproduces best score (0.5983)
│
├── pipeline/                       # Evaluation and on-device deployment
│   ├── eval_local.py               # Quick local Recall@10 evaluation with PyTorch
│   ├── export_onnx.py              # Export best.pt → image_encoder.onnx + text_encoder.onnx
│   ├── compile_and_profile.py      # Compile ONNX to QNN DLC via QAI Hub and profile latency
│   ├── leaderboard_inference.py    # Run leaderboard inference on QAI Hub
│   └── pipeline.py                 # End-to-end runner: export → compile → inference
│
└── dataset_scripts/                # Dataset preparation
    ├── download_all_datasets.sh    # Top-level download entrypoint
    ├── common/
    │   ├── config.py               # Shared dataset config (paths, sample counts, etc.)
    │   └── img2dataset_crawl.py    # Common wrapper for img2dataset webdataset crawling
    ├── downloaders/                # Per-dataset downloaders (13 datasets)
    │   ├── mscoco.py
    │   ├── flickr30k.py
    │   ├── visual_genome.py
    │   ├── docci.py
    │   ├── sbu.py
    │   ├── nocaps.py
    │   ├── redcaps.py
    │   ├── cc3m.py
    │   ├── cc12m.py
    │   ├── coyo700m.py
    │   ├── pixelprose.py
    │   └── pascal50s.py
    └── recaption/                  # Qwen3-VL-8B recaptioning pipeline
        ├── recaption.py            # Main recaptioning script (distributed, --rank 0/1)
        ├── recaption_helper.py     # Auxiliary worker that fills idle GPU capacity
        ├── run_recaption.sh        # Shell script to launch recaptioning jobs
        ├── build_split.py          # Merge recaptions + original captions → train/val JSONL splits
        ├── build_sa1b_recaps.py    # SA-1B specific recaption builder
        ├── export_lpcvc_csv.py     # Convert val JSONL to LPCVC submission CSV format
        └── make_preview.py         # Generate HTML preview of captions
```

---

## Model

| | |
|---|---|
| Architecture | ViT-B-16 (Vision Transformer, patch size 16) |
| Pretrained weights | `dfn2b` (Data Filtering Networks 2B) |
| Framework | [open_clip](https://github.com/mlfoundations/open_clip) |
| Deployment target | Qualcomm XR2 Gen 2 via QAI Hub |
| Evaluation metric | Recall@10 |

---

## Training Datasets

All datasets are downloaded via `dataset_scripts/` and converted to JSONL format using `build_split.py`.

| Dataset | Train | Val | Notes |
|---------|------:|----:|-------|
| RedCaps | 565,754 | 5,000 | Reddit-sourced, noisy captions |
| SBU | 492,607 | 4,975 | User-described image captions |
| CC3M | 347,550 | 3,510 | Conceptual Captions 3M |
| CC12M | 299,436 | 3,024 | Conceptual Captions 12M |
| PixelProse | 113,078 | 1,142 | Dense descriptive captions |
| Visual Genome | 106,997 | 1,080 | Object- and relation-centric captions |
| COYO700M (subset) | 85,009 | 858 | Web-crawled |
| MSCOCO | 81,956 | 827 | High-quality standard benchmark |
| Flickr30k | 30,704 | 310 | High-quality standard benchmark |
| DOCCI | 14,699 | 148 | Detailed descriptive captions |
| NoCaps | 4,400 | 100 | Based on Open Images |
| SA-1B | 2,276 | 100 | SAM segmentation-based |
| Pascal50S | 900 | 100 | Small-scale, evaluation only |
| **Total** | **2,145,366** | **21,174** | |

---

## Step-by-Step Workflow

### 0. Installation

```bash
pip install open_clip_torch transformers torch torchvision
pip install qai_hub  # only needed for on-device deployment
```

### 1. Download Datasets

```bash
# Set the target directory via environment variable, then run
export DATASET_DIR=/path/to/track1_datasets
bash dataset_scripts/download_all_datasets.sh

# Download a specific dataset only
bash dataset_scripts/download_all_datasets.sh coco
bash dataset_scripts/download_all_datasets.sh flickr
```

### 2. Recaption (optional — requires Qwen3-VL-8B)

Generates 4 additional detailed captions per image using a vision-language model.
Example for 2-GPU distributed run:

```bash
cd dataset_scripts/recaption

# GPU 0
python recaption.py --rank 0 --world-size 2 \
    --datasets mscoco flickr30k visual_genome docci

# GPU 1
python recaption.py --rank 1 --world-size 2 \
    --datasets mscoco flickr30k visual_genome docci
```

Monitor progress:
```bash
tail -f logs/rank0.log
tail -f logs/rank1.log
```

### 3. Build Train/Val JSONL Splits

Run after recaptioning is complete. Val split is 1% per dataset (min 100, max 5,000 samples).

```bash
cd dataset_scripts/recaption
python build_split.py
# Outputs:
#   {DATASET_DIR}/splits/all_train.jsonl       (~2.1M samples)
#   {DATASET_DIR}/splits/all_val.jsonl         (~21k samples)
#   {DATASET_DIR}/splits/<dataset>/train.jsonl  (per-dataset)
#   {DATASET_DIR}/splits/vg_docci_train.jsonl  (121k, for stage-2)
```

### 4. Caption Augmentation (optional)

Diversifies original captions using text transformations, separate from recaptioning:

```bash
cd train
python transform_captions.py --config ../configs/b200_dfn2.yaml
```

### 5. Stage-1 Training — Full Dataset

Update `data_root` and `checkpoint_dir` in the config file before running.

```bash
cd train
python train_onecycle.py --config ../configs/b200_dfn2.yaml
```

Checkpoints and logs are saved automatically:
- `checkpoint_dir/best.pt` — best val Recall@10
- `checkpoint_dir/last.pt` — latest epoch (used for resuming)
- `checkpoint_dir/tensorboard/` — TensorBoard logs
- `checkpoint_dir/logs/train_<timestamp>.log` — training log

Training resumes automatically from `last.pt` if interrupted.

**Choosing a config:**

| Config | lr | When to use |
|--------|----|-------------|
| `b200_dfn2.yaml` | 2e-5 | Default — faster convergence |
| `b200_dfn2_2.yaml` | 2e-6 | When overfitting is a concern |

### 6. Stage-2 Training — VG+DOCCI Domain Specialization

Set `init_checkpoint` in `finetune_vg_docci.yaml` to the `best.pt` from stage-1, then run:

```bash
cd train
python train_finetune.py --config ../configs/finetune_vg_docci.yaml
```

- Learning rate is reduced to 5e-6 (one-quarter of stage-1) for careful fine-tuning
- After each epoch, evaluates Recall@10 on 56 sample images to track leaderboard-proxy score
- Training data: `vg_docci_train.jsonl` (Visual Genome + DOCCI, 121,696 samples)

> **To reproduce the best score (0.5983):**  
> Stage-1: train on MSCOCO + Flickr30k + CC3M + CC12M for 6 epochs with `b200_dfn2.yaml`  
> → Stage-2: fine-tune on VG + DOCCI for 3 epochs with `finetune_vg_docci.yaml`

### 7. Local Evaluation

Quick Recall@10 check using the PyTorch model directly, without QAI Hub:

```bash
cd pipeline
python eval_local.py --config ../configs/b200_dfn2.yaml

# Specify a checkpoint explicitly
python eval_local.py --config ../configs/b200_dfn2.yaml \
    --checkpoint /path/to/checkpoints/best.pt
```

### 8. Export to ONNX

```bash
cd pipeline
python export_onnx.py --config ../configs/b200_dfn2.yaml
# Output: checkpoint_dir/exported_onnx/image_encoder.onnx
#         checkpoint_dir/exported_onnx/text_encoder.onnx
```

### 9. Compile and Profile on QAI Hub

```bash
cd pipeline
python compile_and_profile.py --config ../configs/b200_dfn2.yaml \
    --device "XR2 Gen 2 (Proxy)"
# Saves job IDs to: checkpoint_dir/qai_hub_job_ids.yaml
```

### 10. Leaderboard Inference

```bash
cd pipeline
python leaderboard_inference.py \
    --job-ids-yaml /path/to/checkpoints/qai_hub_job_ids.yaml \
    --device "XR2 Gen 2 (Proxy)"
```

### Run Steps 8–10 Together

```bash
cd pipeline
python pipeline.py --config ../configs/b200_dfn2.yaml \
    --device "XR2 Gen 2 (Proxy)"

# Skip steps that are already done
python pipeline.py --config ../configs/b200_dfn2.yaml --skip-export   # ONNX already exists
python pipeline.py --config ../configs/b200_dfn2.yaml --skip-compile  # job_ids.yaml already exists
```

---

## Config Reference

Fields that must be set before running:

```yaml
# Path to the downloaded dataset directory
data_root: /path/to/track1_datasets

# Directory where checkpoints, logs, and TensorBoard events are saved
checkpoint_dir: /path/to/checkpoints/run_name

# finetune_vg_docci.yaml only — path to stage-1 best.pt
init_checkpoint: /path/to/checkpoints/stage1/best.pt
train_jsonl: /path/to/track1_datasets/splits/vg_docci_train.jsonl
```

Key hyperparameters:

| Key | Description | b200_dfn2 | finetune_vg_docci |
|-----|-------------|----------:|------------------:|
| `lr` | Learning rate | 2e-5 | 5e-6 |
| `batch_size` | Batch size (for B200 ×2) | 3350 | 3300 |
| `epochs` | Maximum epochs | 50 | 50 |
| `precision` | Mixed precision mode | bf16 | bf16 |
| `scheduler` | LR scheduler type | onecycle | cosine |
| `warmup_ratio` | Fraction of steps used for warmup | 0.05 | 0.05 |
| `freeze_image_encoder` | Freeze image encoder weights | false | false |

Recommended batch sizes by GPU (larger batches improve CLIP contrastive loss):

| Hardware | Recommended batch_size |
|----------|----------------------:|
| B200 ×2 (183 GB each) | 3350 |
| A100 ×2 (80 GB each) | 1024 |
| RTX 3090 ×1 (24 GB) | 210 |

---

## Results

**Leaderboard scores:**

| Submission | Score | Training strategy |
|------------|------:|-------------------|
| Team best | **0.5983** | 2-stage: general 6 ep (1-caption) → VG+DOCCI 3 ep (3-caption) |
| Single-stage | 0.5908 | 1-stage: 6 datasets × 7 ep (3-caption) |

**Local val Recall@10 by loss function** (measured on the held-out validation split):

| Loss function | Best R@10 |
|---------------|----------:|
| Standard CLIP loss | 0.9480 |
| + Hard Negative Loss | 0.9602 |
| + SoftRecall@10 Loss | **0.9716** |

**Per-dataset fine-tuning results** (each dataset's own val split, Recall@10):

| Dataset | 1-caption (a) | 3-caption (b) | Notes |
|---------|-------------:|-------------:|-------|
| MSCOCO | 0.9150 | **0.9152** | Consistent improvement |
| Flickr30k | **0.9110** | 0.9097 | Consistent improvement |
| SBU | **0.9150** | 0.9189 | 3-caption converges less stably |
| DOCCI | **0.9094** | 0.9082 | 1-caption more stable |
| Visual Genome | 0.8987 | **0.9062** | 3-caption more effective |
| NoCaps | 0.9071 | 0.9071 | Small dataset — training unstable |
| RedCaps | 0.8868 ↓ | 0.9064 ↓ | Performance degrades — exclude from training |