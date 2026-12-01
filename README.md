# LG-GraspNet: Grid-Aligned Tri-Branch LoRA and Online Candidate Ranking for Language-Driven Grasp Detection

Official PyTorch implementation of **LG-GraspNet**, a single-pass dense detector for language-driven planar grasp detection on **Grasp-Anything++**.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Overview of LG-GraspNet"/>
</p>

## Overview

LG-GraspNet predicts an oriented 2D grasp rectangle `(x, y, w, h, θ)` from an RGB image and a natural-language instruction (including part-level prompts such as *"lift the mug by its handle"*):

1. **Exact 24×24 Grid Alignment**: Square-padded images are resized to `336²` for **CLIP ViT-L/14** (`336/14 = 24`) and `384²` for **DINOv3 ViT-H+/16** (`384/16 = 24`), aligning both vision backbones without spatial interpolation.
2. **Prior-Gated Fusion & FiLM-DPT Decoder**: A cosine similarity prior gates projected DINOv3 and CLIP features before 2-layer word cross-attention, and sentence-conditioned FiLM modulates multi-scale DINOv3 skips (`L8/L16/L24`) to produce a shared `384²×64` feature map `D` and five dense grasp maps (`Q`, `cos 2θ`, `sin 2θ`, `w`, `h`).
3. **Tri-Branch Q/V LoRA (`0.99%` trainable)**: Base weights (`1.27B`) stay frozen while rank-8 (`α=16`) Q/V LoRA adapts all 68 transformer blocks across DINOv3, CLIP vision, and CLIP text (`2.39M` LoRA params).
4. **Joint Online Candidate Ranking (zero test overhead)**: During training only, a `107K` online Top-5 ranker pools oriented `3×5` ROI features from `D` and optimizes BCE + pairwise ranking loss under live grasp-metric labels (`IoU > 0.25`, `|Δθ| ≤ 30°`). Omitting the ranker at inference improves plain quality-map decoding to **66.35% H**.

## Main Results on Grasp-Anything++

All controlled runs use the official Grasp-Anything++ split (LGD commit `501904d`: `8,374` train scenes / `28,621` prompts; `412` seen test scenes / `1,376` prompts; `193` unseen test scenes / `601` prompts) with identical seeds, batch size `48`, and `30k` steps.

| Method | Trainable Params | Seen (%) | Unseen (%) | Harmonic Mean *H* (%) |
| :--- | :---: | :---: | :---: | :---: |
| Frozen Backbones + Decoder | 10.2M (0.80%) | 69.84 | 43.93 | 53.93 |
| Full Fine-Tuning (FSDP) | 1.28B (100%) | 68.82 | 48.25 | 56.73 |
| Single LoRA: CLIP Vision | 11.0M (0.86%) | 70.78 | 47.59 | 56.91 |
| Single LoRA: DINOv3 | 11.5M (0.90%) | 71.29 | 47.42 | 56.96 |
| Single LoRA: CLIP Text | 10.5M (0.82%) | 70.78 | 50.42 | 58.89 |
| Tri-Branch LoRA (Base) | 12.6M (0.98%) | 71.29 | 59.40 | 64.81 |
| + Post-Trained Ranker (ep. 4) | 12.7M (0.99%) | 71.73 | 60.73 | 65.77 |
| **LG-GraspNet (Joint, Ranker-On)** | 12.7M (0.99%) | **72.31** | 60.57 | 65.92 |
| **LG-GraspNet (Joint, Q-Map)** | **12.6M\* (0.99%)** | 71.95 | **61.56** | **66.35** |

\* *The 107K online ranker is used during training only and omitted at inference.*

## Repository Structure

```text
LG-GraspNet/
├── assets/
│   └── architecture.png             # Model architecture overview
├── lg_graspnet/
│   ├── model.py                     # Grid-aligned CLIP/DINOv3 encoders, prior-gated fusion, FiLM-DPT decoder
│   ├── finetuning.py                # Tri-branch Q/V LoRA adapters and FSDP/DDP utilities
│   ├── joint_model.py               # Online Top-5 NMS, 3×5 oriented ROI pooling, 107K candidate ranker
│   ├── objective.py                 # Focal + masked Smooth L1 dense grasp loss
│   ├── data.py                      # Square padding, central width-thirds targets, original-coordinate decoding
│   ├── runtime.py                   # Checkpoint loading and batched inference helpers
│   ├── official_checkpoint.py       # Distributed checkpointing
│   ├── prepare_official.py          # Official Grasp-Anything++ split builder with SHA-256 audit
│   ├── prepare_opt_data.py          # Disjoint seen dev split and part-mask data preparation
│   ├── prepare_data.py              # Small subset preparation for smoke testing
│   ├── train_official.py            # Controlled 30k-step training (frozen / full / single-branch / tri-branch LoRA)
│   ├── train_joint.py               # Joint tri-branch LoRA + online candidate ranking training
│   ├── train_candidate_ranker.py    # Post-trained Top-5 candidate ranker baseline
│   ├── train_part_localizer.py      # Auxiliary part-mask localizer ablation
│   ├── evaluate_official.py         # Official Top-1 evaluation (rotated IoU > 0.25, |Δθ| ≤ 30°)
│   ├── evaluate_joint.py            # Paired evaluation for joint models (Q-Map vs. Ranker-On)
│   ├── infer.py                     # Single-image / manifest inference (base & LoRA checkpoints)
│   ├── infer_joint.py               # Single-image / manifest inference (joint checkpoints)
│   └── benchmark_finetuning.py      # Throughput and GPU memory benchmark
├── scripts/
│   ├── run_branch_ablation.py       # Single-branch LoRA ablation runner
│   ├── collect_branch_results.py    # Branch ablation result aggregator
│   ├── dev_fusion_audit.py          # Weight midpoint merging and dev-set fusion audit
│   └── compare_posttrain.py         # Post-training baseline comparison utility
├── requirements.txt
└── LICENSE
```

## Setup

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Pretrained Backbones

Place the frozen base checkpoints under `checkpoints/`:

```text
checkpoints/
├── openai-clip-vit-large-patch14-336/
│   └── ViT-L-14-336px.pt
└── dinov3-vith16plus/               # Hugging Face local directory for facebook/dinov3-vith16plus-pretrain-lvd1689m
```

### 3. Dataset Preparation

Download [Grasp-Anything++](https://airvlab.github.io/grasp-anything/docs/download/) and prepare the official scene-disjoint manifests (`datasets/grasp_pp_lgd_501904d`):

```bash
python -m lg_graspnet.prepare_official --help
```

## Training & Evaluation

### Train LG-GraspNet (Joint Tri-Branch LoRA + Online Candidate Ranking)

```bash
torchrun --standalone --nproc-per-node=6 -m lg_graspnet.train_joint   --data datasets/grasp_pp_lgd_501904d   --out runs/lg_graspnet_joint   --steps 30000   --batch 48   --lr 1e-4   --rank-weight 0.1   --rank-warmup 1500   --seed 42
```

### Train Tri-Branch / Single-Branch LoRA or Frozen / Full Baselines

```bash
torchrun --standalone --nproc-per-node=6 -m lg_graspnet.train_official   --mode lora   --lora-branch all   --data datasets/grasp_pp_lgd_501904d   --out runs/tri_branch_lora_base   --steps 30000   --batch 48   --lr 1e-4
```

### Official Top-1 Evaluation

```bash
python -m lg_graspnet.evaluate_joint   --weights runs/lg_graspnet_joint/final.pt   --data datasets/grasp_pp_lgd_501904d   --out runs/lg_graspnet_joint/eval
```

### Single-Image Inference

```bash
python -m lg_graspnet.infer_joint   --image path/to/image.jpg   --prompt "Lift the mug by its handle."   --weights runs/lg_graspnet_joint/final.pt   --ranking off   --out runs/demo_output
```

Use `--ranking off` for the zero-overhead quality-map decoder (66.35% *H*) or `--ranking on` / `--ranking both` to compare with ranker-rescored Top-5 candidates.

## License

This project is released under the [MIT License](LICENSE).
