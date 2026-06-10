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

# Efficient Image-Text Retrieval for Edge Devices

**Team:** CRA  
**Competition:** 2026 IEEE Low-Power Computer Vision Challenge (LPCVC) Track 1  
**Leaderboard:** Rank 43 / Best Score 0.5983  
**GitHub:** https://github.com/unhappy1030/efficient-image-text-retrieval  
**Demo Video:** [\[YouTube link\]](https://youtu.be/ZHhenfWEXJU)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Task and Method](#2-task-and-method)
3. [Experiments](#3-experiments)
4. [Result Analysis](#4-result-analysis)
5. [Conclusion](#5-conclusion)
6. [References](#6-references)

---

## 1. Introduction

Deep learning-based computer vision technologies have advanced remarkably in recent years, playing a pivotal role in solving a wide range of real-world problems in domains such as autonomous driving, robotics, and mobile applications. However, high-performance computer vision models are typically designed for large-scale cloud servers or powerful GPU environments, imposing significant constraints on their direct deployment to edge devices where power and computational resources are severely limited.

To overcome these limitations and discover practical lightweight computer vision solutions capable of operating in edge environments, the 2026 IEEE Low-Power Computer Vision Challenge (LPCVC), sponsored by Qualcomm, was established. Moving away from the conventional AI development paradigm centered on heavy cloud GPU servers, this challenge embraces the core philosophy of designing and deploying lightweight models optimized specifically for on-device environments such as smartphones, smart devices, and AI PCs.

The 2026 LPCVC consists of three core tracks targeting practical real-world applications. Track 1 addresses image-to-text retrieval by identifying semantic similarities between visual and textual data; Track 2 focuses on low-power action recognition in video sequences; and Track 3 tackles AI-generated image detection and explanation. The present study participates in Track 1, which serves as a foundational component of on-device multimodal AI, with the goal of developing an efficient model for open-world image-to-text retrieval.

Track 1 defines the task of retrieving the most relevant textual descriptions for a given input image from a large candidate pool, under strict hardware and software constraints designed for real-time edge execution. Submitted models are evaluated on Qualcomm's next-generation XR platform, specifically the Qualcomm XR2 Gen 2 device, and all model compilation, profiling, and inference must be performed through the Qualcomm AI Hub toolbox. Evaluation follows a two-stage process: first, a latency constraint requires that the combined inference time of the image and text encoders be **35 ms or less** to qualify as a valid submission; among qualifying models, final rankings are determined by **Recall@Top10** accuracy.

The primary objective of this study is to maximize open-world image-to-text retrieval accuracy while strictly adhering to the 35 ms latency constraint. To this end, we adopt DFN ViT-B/16 as the backbone and apply a range of training techniques including high-quality data filtering, caption regeneration (Recaption), two-stage curriculum fine-tuning, and Hard Negative Mining. The remainder of this paper presents the detailed architecture and pipeline of our proposed method, followed by comprehensive experimental results and analysis.

---

## 2. Task and Method

### 2.1 Task Definition

The task addressed in this study is **Open-World Image-to-Text Retrieval**. Given a single query image, the goal is to rank and return the most relevant captions from a pool of approximately 300 candidate text descriptions. The evaluation metric is **Recall@10**, which measures the proportion of queries for which the correct caption appears within the top 10 retrieved results.

Model input/output specifications are fixed as follows:

- **Image encoder input:** `float32` RGB image array, shape `[1, 3, 224, 224]`
- **Text encoder input:** `int32` token array, maximum length 77, shape `[1, 77]`
- **Text preprocessing:** standardized using the OpenAI CLIP tokenizer
- **Output:** image embedding vector and text embedding vector → retrieval ranking via cosine similarity

### 2.2 Deployment Pipeline

Per competition requirements, all models trained in PyTorch must be converted through the following pipeline for on-device inference:

```
PyTorch (best.pt)
      ↓
ONNX export (export_onnx.py)
      ↓  image_encoder.onnx
         text_encoder.onnx
      ↓
Qualcomm AI Hub compilation (compile_and_profile.py)
      ↓
QNN model → XR2 Gen 2 on-device inference
```

### 2.3 Model Architecture

#### Backbone Selection

We evaluated several candidate backbones including OpenAI CLIP, MetaCLIP, MobileClip, EVA02-CLIP, DFN-CLIP, and EfficientNet-Lite with Linear Projection. The final backbone was selected based on the following criteria:

| Criterion | Description |
|-----------|-------------|
| Latency | Combined image + text encoder inference time ≤ 35 ms |
| Accuracy | Recall@10 on the sample dataset |
| Conversion compatibility | Successful ONNX → QNN conversion |

Key backbone comparison results are as follows:

| Model | Inference Time | Sample Score | Leaderboard Score | Note |
|-------|---------------|-------------|------------------|------|
| OpenAI CLIP ViT-B/32 | ~70.0 ms | 0.7536 | - | Latency exceeded |
| MetaCLIP ViT-B/32 | ~10.5 ms | 0.7199 | 0.4839 | Low accuracy |
| MobileClip2-S4 | 45.6 ms | 0.0543 | Disqualified | Timeout |
| EVA02 ViT-B/16 | 25.6 ms | 0.7481 | 0.5284 | Slower inference |
| **DFN-CLIP ViT-B/16** | **16.2 ms** | **0.7687** | **0.5466+** | **Selected** |

**DFN-CLIP ViT-B/16** (pretrained on `dfn2b`) was selected as the final backbone. With a fast inference time of 16.2 ms and strong baseline accuracy, it offers the best balance of speed and performance within the latency constraint.

#### Model Architecture

```
Image input [1, 3, 224, 224]
        ↓
  DFN ViT-B/16 Image Encoder
  (patch_size=16, QuickGELU activation)
        ↓
  Image embedding vector

Text input [1, 77]
        ↓
  DFN ViT-B/16 Text Encoder
        ↓
  Text embedding vector

→ Cosine similarity → Recall@10 ranking
```

### 2.4 Training Datasets

#### Dataset Overview

We collected and curated multiple public image-text pair datasets for training. The final training corpus consists of **2,145,366** samples in total.

| Dataset | Train | Val | Characteristics |
|---------|------:|----:|-----------------|
| RedCaps | 565,754 | 5,000 | Reddit-based, noisy |
| SBU | 492,607 | 4,975 | User-generated captions |
| CC3M | 347,550 | 3,510 | Conceptual Captions 3M |
| CC12M | 299,436 | 3,024 | Conceptual Captions 12M |
| PixelProse | 113,078 | 1,142 | Detailed descriptive captions |
| Visual Genome (VG) | 106,997 | 1,080 | Object-relationship captions |
| COYO700M (subset) | 85,009 | 858 | Large-scale web-crawled |
| MSCOCO | 81,956 | 827 | High-quality standard captions |
| Flickr30k | 30,704 | 310 | High-quality standard captions |
| DOCCI | 14,699 | 148 | Long-form descriptive captions |
| NoCaps | 4,400 | 100 | Open Images-based |
| SA-1B | 2,276 | 100 | SAM segmentation-based |
| Pascal50S | 900 | 100 | Small-scale evaluation only |
| **Total** | **2,145,366** | **21,174** | |

#### Caption Regeneration (Recaption)

To address noise and quality issues in the original captions, we used **Qwen3-VL-8B** to regenerate captions across the datasets. Applying Recaption improved the leaderboard score from 0.5466 to **0.5855**, a gain of approximately 3.9 percentage points.

Each sample stores up to 5 captions (1 original + 4 regenerated), used during training in one of two modes:

- **Mode a (1 caption):** randomly select one caption per image per batch
- **Mode b (3 captions):** use 3 captions per image as separate training pairs (data augmentation effect)

### 2.5 Training Techniques

#### Base Loss: CLIP Contrastive Loss

We use the standard CLIP contrastive loss as the foundation, which maximizes cosine similarity between matching image-text pairs while minimizing similarity between non-matching pairs within each batch.

#### Hard Negative Mining

We identify hard negatives within each batch — samples with high similarity to the query but not the correct match — and apply additional penalties on top of the standard CLIP loss:

```
Loss = (1 - α) × ClipLoss + α × HardNegativeLoss
```

- `k=10`: top-10 hard negatives per batch used
- `α=0.5`: weight of the hard negative loss term

#### SoftRecall@10 Loss

We introduce a differentiable surrogate loss that directly approximates the Recall@10 evaluation metric, using a sigmoid-based soft rank approximation to make the ranking objective differentiable:

```
Loss = (1 - β) × ClipLoss + β × SoftRecall@K
```

- `tau=10.0`: sigmoid temperature parameter
- `β=0.3`: weight of the SoftRecall loss term
- `K=10`: directly optimizing Recall@10

#### LLRD (Layer-wise Learning Rate Decay)

We apply layer-wise learning rate decay across transformer layers, assigning higher learning rates to upper layers (projection head) and lower rates to lower layers (stem), preserving pretrained features while enabling task-specific adaptation:

```
stem LR ≈ base_lr × 0.75^12 ≈ 1.6e-7
head LR = base_lr = 2e-6 ~ 5e-6
```

#### Two-Stage Curriculum Fine-tuning

Our best-performing model was trained using a two-stage curriculum strategy:

```
[Stage 1] General data training
DFN pretrained (dfn2b)
        ↓
MSCOCO + Flickr30k + CC3M (subset) + CC12M (subset)
Mode: a (1 caption per image)
Epochs: 6 / Batch size: 3,350 (NVIDIA B200 × 2)
        ↓
[Stage 2] Domain-specific fine-tuning
Visual Genome + DOCCI
Mode: b (3 captions per image)
Epochs: 3 / LR: 5e-6
        ↓
Final model → ONNX → QAI Hub → Leaderboard 0.5983
```

Training general image-text alignment in Stage 1, then fine-tuning on object-relation (VG) and detailed-description (DOCCI) data in Stage 2 consistently outperformed single-stage joint training.

---

## 3. Experiments

### 3.1 Experimental Setup

| Item | Details |
|------|---------|
| Local training | Local GPU server (Phase 0–5) |
| B200 training | NVIDIA B200 (Blackwell) × 2, VRAM 183 GB × 2 |
| Precision | bf16 (B200) / fp16 (local) |
| Batch size | Local: 210–400 / B200: 3,350 |
| Parallelism | DataParallel |
| Inference evaluation | Qualcomm AI Hub, XR2 Gen 2 (Proxy) |

### 3.2 Backbone Search

We systematically explored backbones that fit within the 35 ms latency constraint.

| Model | Inference Time | Sample Score | Leaderboard | Note |
|-------|---------------|-------------|-------------|------|
| OpenAI CLIP ViT-B/32 | 70.0 ms | 0.7536 | - | ❌ Latency exceeded |
| OpenAI CLIP ViT-B/16 | 34.8 ms | 0.7299 | - | ⚠️ Borderline |
| MetaCLIP ViT-B/32 | 10.5 ms | 0.7199 | 0.4839 | Low accuracy |
| MobileClip2-S4 | 45.6 ms | 0.0543 | Disqualified | ❌ Timeout |
| EfficientNet-Lite0 + Linear | 5.5 ms | 0.0415 | - | Accuracy too low |
| EVA02 ViT-B/16 | 25.6 ms | 0.7481 | 0.5284 | Competitive |
| **DFN-CLIP ViT-B/16** | **16.2 ms** | **0.7687** | **0.5466** | ✅ Selected |
| ConvNeXt-Base | 16.2 ms | 0.7494 | 0.5422 | Comparison |

Lightweight architectures based on EfficientNet-Lite0 and MobileNet with Linear Projection achieved inference times of 3–6 ms but yielded Sample Scores of only 0.04–0.07, far below the performance threshold, and were excluded from further consideration.

### 3.3 Fine-tuning Experiments by Phase

#### Phase 0–2: Hyperparameter Search

Initial experiments were conducted on a local GPU using ~118k samples (CC3M + CC12M subset).

| Experiment | LR | WD | Notes | Result |
|-----------|----|----|-------|--------|
| Baseline (DFN) | 2e-5 | 0.2 | Reference | Overfitting tendency |
| WD tuning | 2e-6 | 0.05 | LR & WD optimization | Stable convergence |
| Image encoder frozen | 2e-5 | 0.2 | Freeze image encoder | Underperforms, excluded |
| ConvNeXt-Base | 2e-6 | 0.05 | Backbone comparison | R@10=0.9480 (epoch 1) |

LR=2e-5 and WD=0.2 were found to be excessive; LR=2e-6 and WD=0.05 yielded the most stable training.

#### Phase 3: LLRD

| Config | LR | LLRD | Sample Score | Leaderboard |
|--------|----|----|-------------|-------------|
| filtered2 (baseline) | 2e-5 | ✗ | 0.7699 | **0.5855** |
| filtered5 | 5e-6 | 0.75 | 0.7592 | - |
| filtered5_2 | 2e-6 | 0.75 | **0.7734** | 0.5802 |

LLRD improved Sample Score but yielded limited gains on the leaderboard relative to the baseline.

#### Phase 4: Hard Negative Mining

| Config | LR | hn_alpha | Sample Score | Leaderboard |
|--------|----|---------:|-------------|-------------|
| hard_neg | 2e-6 | 0.3 | 0.7610 | - |
| hard_neg_tuned | 2e-6 | 0.5 | **0.7711** | **0.5824** |
| HN + LLRD | 2e-6 | 0.5 | 0.7711 | - |
| HN + LLRD + FP16 | 2e-6 | 0.5 | - | - |

Hard Negative Mining improved Sample Score, but alone did not surpass the baseline leaderboard score of 0.5855.

#### Phase 5: SoftRecall@10 Loss

| Config | LR | beta | Local Val R@10 | Note |
|--------|----|----|---------------|------|
| transformed7 | 2e-6 | 0.3 | **0.9715** | epoch 14 |
| **transformed7_2** | 2e-6 | 0.3 | **0.9716** | **Best local** |

SoftRecall Loss achieved the highest local validation R@10 (0.9716), and this model was used for ONNX export and QAI Hub submission.

#### B200 Large-Batch Experiments

| Stage | Batch | LR | Scheduler | Leaderboard |
|-------|------|----|----------|-------------|
| b200_dfn (initial) | 512 | 2e-6 | OneCycle | - |
| b200_dfn2 | 3,350 | 2e-5 | OneCycle | - |
| b200_dfn2_2 | 3,350 | 2e-6 | OneCycle | 0.5186 |
| b200_dfn2_3 | 3,350 | 2e-5 | Cosine | 0.5186 |
| **finetune_vg_docci** | 3,300 | 5e-6 | Cosine | **0.5983** |

Expanding the batch size from 512 to 3,350 provided more diverse negative pairs per step, improving performance. The two-stage curriculum fine-tuning (finetune_vg_docci) achieved the team's best score of **0.5983**.

### 3.4 Per-Dataset Fine-tuning Analysis

We fine-tuned on each dataset independently to characterize its contribution.

| Dataset | Mode-a R@10 | Mode-b R@10 | Trend | Note |
|---------|----------:|----------:|-------|------|
| MSCOCO | 0.9150 | **0.9152** | ↑ Improving | High quality, stable |
| Flickr30k | **0.9110** | 0.9097 | ↑ Improving | High quality, stable |
| DOCCI | **0.9094** | 0.9082 | ↑ Improving | Detailed captions effective |
| SBU | **0.9150** | 0.9189 | ~ Fluctuating | Stable overall |
| Visual Genome | 0.8987 | **0.9062** | ↑ Improving | Mode b more effective |
| NoCaps | 0.9071 | 0.9071 | ~ Fluctuating | Small-scale, unstable |
| RedCaps | 0.9025→0.8868 | 0.9196→0.9064 | **↓ Degrading** | Noisy, hurts performance |

---

## 4. Result Analysis

### 4.1 Overall Performance Comparison

The leaderboard score progression across our main submitted models is summarized below.

| Model / Experiment | Leaderboard Score | Key Strategy |
|-------------------|------------------:|-------------|
| DFN-CLIP ViT-B/16 (baseline fine-tuning) | 0.5466 | Baseline |
| + Data filtering | 0.5584 | Remove noisy captions |
| + Recaption (Qwen3-VL-8B) | **0.5855** | Improve caption quality |
| + Hard Negative Mining | 0.5824 | Harder negatives |
| ConvNeXt-Base fine-tuning | 0.5422 | Backbone comparison |
| EVA02 ViT-B/16 fine-tuning | 0.5374 | Backbone comparison |
| B200 large-batch training | 0.5983 | Larger batch + curriculum |
| **Final (two-stage curriculum)** | **0.5983** | **Team best** |

### 4.2 Key Findings

**1. Caption quality has a decisive impact on performance.**

Applying Recaption improved the leaderboard score from 0.5466 to 0.5855, a gain of approximately 3.9 percentage points. This suggests that improving data quality contributes more to performance than changes to model architecture or hyperparameter tuning alone. Notably, noisy datasets such as RedCaps caused performance degradation upon fine-tuning, indicating the importance of data curation.

**2. Two-stage curriculum fine-tuning outperforms single-stage joint training.**

The model trained with Stage 1 on general data (MSCOCO, Flickr30k, etc.) followed by Stage 2 fine-tuning on fine-grained description data (VG, DOCCI) achieved 0.5983, outperforming the model trained jointly on six datasets in a single stage (0.5908) by 0.75 percentage points. This demonstrates the effectiveness of strategically ordering and composing training data according to its characteristics.

**3. Large batch sizes benefit CLIP-style contrastive learning.**

CLIP contrastive learning benefits from more negative pairs per batch, as larger batches expose the model to a greater variety of contrastive examples. Training with a batch size of 3,350 on the B200 GPU yielded consistent gains over local experiments, confirming that large-batch training directly contributes to model quality in this setting.

**4. SoftRecall Loss is effective locally but shows limited generalization on the leaderboard.**

SoftRecall Loss achieved the highest local validation R@10 of 0.9716 on in-distribution data. However, its generalization to the out-of-distribution leaderboard test set requires further investigation.

**5. VG + DOCCI combination is effective for learning fine-grained visual descriptions.**

Fine-tuning on Visual Genome (object-relation captions) and DOCCI (long-form descriptions) together in Stage 2 produced meaningful leaderboard improvements. Visual Genome data in particular proved more effective when trained in Mode b (3 captions per image).

### 4.3 Latency vs. Accuracy Trade-off

Among the models explored in this study, DFN-CLIP ViT-B/16 offers the best speed-accuracy balance within the 35 ms constraint. EVA02 ViT-B/16, while achieving a higher sample score than MetaCLIP variants, is slower (25.6 ms) and yields lower leaderboard scores than the DFN model. Lightweight architectures such as EfficientNet-Lite0 achieve sub-5 ms inference but at the cost of dramatically reduced retrieval quality. These results suggest that at the current state of the art, a ViT-B/16-scale model is necessary to achieve high-quality image-text retrieval on edge devices.

---

## 5. Conclusion

This study participated in 2026 IEEE LPCVC Track 1 and developed a lightweight multimodal model that maximizes open-world image-text retrieval accuracy under a strict 35 ms latency constraint. The main contributions and conclusions are as follows.

First, we demonstrated the **importance of backbone selection**. Through systematic evaluation of multiple CLIP-family models, DFN-CLIP ViT-B/16 was found to provide the optimal speed-accuracy balance within the 35 ms constraint.

Second, we showed that **improving data quality is the most effective method for boosting performance**. Caption regeneration using Qwen3-VL-8B led to a ~3.9 percentage point improvement on the leaderboard, a larger gain than any single change to model architecture or hyperparameter tuning.

Third, we demonstrated that **two-stage curriculum fine-tuning outperforms single-stage joint training**. Fine-tuning first on general data and then on fine-grained descriptive data (VG + DOCCI) enabled the model to achieve the team's best leaderboard score of 0.5983.

Fourth, we confirmed **the synergy between large-batch training and CLIP contrastive learning**. Large-batch training on the NVIDIA B200 GPU provided richer negative pairs per step, contributing directly to improved model performance.

Future directions include leveraging SA-1B captions regenerated by Qwen3-VL-30B, combining SoftRecall Loss with large-batch B200 training, re-training after removing low-quality datasets such as RedCaps, and exploring ensemble methods or knowledge distillation for further performance gains.

---

## 6. References

1. Radford, A., et al. "Learning transferable visual models from natural language supervision." *ICML* 2021. (CLIP)
2. Sun, Q., et al. "EVA-CLIP: Improved Training Techniques for CLIP at Scale." *arXiv* 2023.
3. Fang, Y., et al. "Data Filtering Networks." *arXiv* 2023. (DFN-CLIP)
4. Xu, H., et al. "MetaCLIP: Demystifying CLIP Data." *ICLR* 2024.
5. Vasu, P. K. A., et al. "MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training." *CVPR* 2024.
6. Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context." *ECCV* 2014.
7. Young, P., et al. "From image descriptions to visual denotations." *TACL* 2014. (Flickr30k)
8. Krishna, R., et al. "Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations." *IJCV* 2017.
9. Changpinyo, S., et al. "Conceptual 12M." *CVPR* 2021.
10. Sharma, P., et al. "Conceptual Captions." *ACL* 2018.
11. Qualcomm AI Hub. https://aihub.qualcomm.com/
12. 2026 IEEE Low-Power Computer Vision Challenge. https://lpcv.ai/2026LPCVC/tracks/track1/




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