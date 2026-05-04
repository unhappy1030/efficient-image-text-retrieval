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