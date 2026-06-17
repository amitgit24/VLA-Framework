# Qwen3-VL 2B — Robotic Manipulation Fine-Tuning
v2 verison is where some changes made compared to old version : base qwen 30000 model ckpt and [Robot subtask] tag is used.


## What Is Being Trained

This project fine-tunes **Qwen3-VL-2B-Instruct**, a 2-billion-parameter Vision-Language Model, for **robotic manipulation**. The model is trained to take multi-view RGB images (up to 4 static camera views per episode — e.g., wrist camera, front camera, side camera) paired with natural language task instructions, and predict discretized robot action tokens representing the next motion command.

| Property | Value |
|----------|-------|
| **Base model** | `Qwen3-VL-2B-Instruct` |
| **Architecture** | Qwen3VLForConditionalGeneration |
| **Parameters** | 2B |
| **Text layers** | 28 decoder layers, 2048 hidden size, 16 attention heads (8 KV heads) |
| **Vision encoder** | 24-layer ViT, 1024 hidden size, patch_size=16, temporal_patch_size=2 |
| **Input modality** | Multi-view RGB images (static camera frames, not video) |
| **Output** | Discretized robot action tokens (`<bin_0>` → `<bin_4095>`) |
| **Action encoding** | DCT compression → BPE tokenization → mapped into Qwen vocab space |
| **Training type** | Supervised fine-tuning with label masking (only action tokens trained, prompt masked) |

---

## Project Structure

```
QWEN_Pretraining_Final/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template (secrets)
│
├── checkpoints/                     # All training checkpoints saved here
│   └── checkpoint-XXXXX/           # Per-step checkpoint directories
│
├── scripts/
│   └── run_training.sh              # Main training launch script
│
├── configs/
│   └── accelerate_config.yaml       # HuggingFace Accelerate distributed training config
│
├── src/
│   ├── train.py                     # Core training loop (DDP, loss, eval, logging)
│   ├── dataset.py                   # Data loading, preprocessing, collation
│   └── tokenizer/                   # Action token processor
│       ├── action_processor.py      # UniversalActionProcessor (DCT + BPE)
│       ├── processor_config.json    # Processor configuration
│       ├── tokenizer_config.json    # Tokenizer wrapper config
│       └── tokenizer.json           # BPE tokenizer vocabulary
│
├── inference/
│   ├── inference.py                 # Single-checkpoint inference (basic)
│   ├── inference_analysis.py        # A/B comparison: Conv3d vs Linear GEMM patch embedding
│   ├── inference_skip_layers.py     # Inference with truncated decoder layers
│   └── inference_pipeline_test.py  # Inference skipping intermediate layers (keep final)
│
├── tools/
│   ├── calculate_stats.py           # Compute p01/p99 normalization stats from parquet files
│   ├── benchmark_loader.py          # Benchmark data loading throughput
│   └── test_loader.py               # Smoke-test the dataset pipeline
│
└── Qwen3-VL-2B-Instruct/           # Trained model weights (final output)
    ├── model.safetensors            # ~4GB model weights
    ├── config.json
    ├── tokenizer.json
    └── ...
```

---

## Training Configuration

All hyperparameters as used in `scripts/run_training.sh`:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `--batch_size` | 8 | Per-GPU batch size |
| `--gradient_accumulation_steps` | 16 | **Effective batch size = 8 × 2 GPUs × 16 = 256** |
| `--learning_rate` | 2e-5 | AdamW optimizer |
| `--warmup_steps` | 1000 | Linear warmup |
| `--max_steps` | 1,000,000 | Full training budget |
| `--max_seq_length` | 2048 | Token context window |
| `--frames_per_episode` | 4 | Camera views loaded per robot episode |
| `--val_split_ratio` | 0.15 | 15% of data held out for validation |
| `--eval_steps` | 400 | Validation frequency |
| `--save_steps` | 500 | Checkpoint save frequency |
| `--log_freq` | 10 | W&B log every N steps |
| `--workers` | 10 | DataLoader worker processes |
| `--buffer_size` | 10 | Shuffle buffer size |
| `--bf16` | enabled | BFloat16 mixed precision |
| `--use_flash_attention` | enabled | Flash Attention 2 for memory efficiency |
| `--use_linear_patch` | enabled | Replace Conv3d patch embed with Linear GEMM (~10× speedup) |
| `--gradient_checkpointing` | enabled | Trade compute for memory |
| GPUs | 2 | Data-parallel via Accelerate DDP |
| NCCL P2P | disabled | `NCCL_P2P_DISABLE=1` (PCIe topology workaround) |

---

## Dataset Composition

Training data is a **weighted mixture** of three categories:

### Category Weights
| Category | Weight | Description |
|----------|--------|-------------|
| `Dataset_Action` | 15% | Raw robot action trajectories |
| `Dataset_Subtask` | 45% | Instruction-following / subtask completion |
| `Dataset_web` | 40% | Web-sourced VQA for general vision grounding |

### Action Datasets (within 15%)
| Dataset | Weight |
|---------|--------|
| Droid | 70% |
| Bridge | 10% |
| Stanford Hydra | 10% |
| VIOLA | 5% |
| Fanuc | 5% |

### Subtask Datasets (within 45%)
| Dataset | Weight |
|---------|--------|
| Cobot Magic | 30% |
| RMC Aida | 25% |
| RoboTwin | 30% |
| R1 Lite | 3% |
| Multi Object Manipulation Assembly | 2% |
| Split Aloha | 10% |

### Web / VQA Datasets (within 40%)
| Dataset | Weight |
|---------|--------|
| Cambrian | 60% |
| Capsfusion | 10% |
| Pixmo Caption | 9% |
| VQA Dataset | 10% |
| OpenImages | 11% |

---

## Action Token System

Robot actions are encoded into the Qwen vocabulary using a custom pipeline:

```
Raw action array
      ↓
DCT (Discrete Cosine Transform) — compresses temporal action sequence
      ↓
Quantize coefficients (scale = 10)
      ↓
BPE tokenization (vocab_size = 2048, min_token = -354)
      ↓
Map into Qwen vocab space: vocab_anchor = vocab_size - 1 - 200
      ↓
Action tokens: <bin_0> … <bin_4095>
```

During training, **only action tokens in the assistant response are used for loss** — prompt tokens and instruction tokens are masked with `-100`.

---

## Environment Setup

Create a dedicated conda environment (`qwen-action`, Python 3.11) and install the
pinned dependencies. This environment is used for both **pre-training** and
**post-training** of the Qwen-Action-Expert model.

```bash
conda create -n qwen-action python=3.11 -y
conda activate qwen-action

cd Policy/QWEN_Action_expert
pip install -r requirements.txt
```

> `requirements.txt` is an exact `pip freeze` of the tested training env
> (`qwen3vl`), pinned to versions validated on **Ubuntu 24.04.4 LTS, CUDA 12.8
> (Blackwell)**. On a different CUDA/GPU setup you may need to adjust the
> `torch` / `torchvision` pins to match your CUDA build before installing.

---

## How to Run Training

### 1. Set up environment variables
```bash
cp .env.example .env
# Edit .env — add your WandB API key, verify paths
source .env
```

### 2. Launch training
```bash
bash scripts/run_training.sh
```

### 3. Resume from a checkpoint
```bash
export RESUME_CKPT="checkpoints/pretrain_Mar24_v3/checkpoint-26500"
bash scripts/run_training.sh
```
Leave `RESUME_CKPT` unset (or empty) to start fresh — no script edits needed.

### 4. Monitor with W&B
Training logs to project `QWEN_3_pretraining` on Weights & Biases. Open your W&B dashboard to track loss, grad norm, learning rate, and evaluation metrics.

---

## Inference

### Single checkpoint (basic)
```bash
cd inference/
python inference.py \
    --dataset RoboTwin \
    --checkpoint ../checkpoints/checkpoint-26500
```

### A/B comparison (Conv3d vs Linear GEMM patch embed)
```bash
python inference_analysis.py \
    --dataset RoboTwin \
    --checkpoint ../checkpoints/checkpoint-26500
```

### Layer truncation experiment
```bash
python inference_skip_layers.py \
    --dataset RoboTwin \
    --layer 18 \
    --checkpoint ../checkpoints/checkpoint-26500
```

### Layer skip experiment (keep final layer, skip intermediates)
```bash
python inference_pipeline_test.py \
    --dataset RoboTwin \
    --layer 20 \
    --checkpoint ../checkpoints/checkpoint-26500
```

---

## Distributed Training Config (`configs/accelerate_config.yaml`)

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
mixed_precision: bf16
num_machines: 1
num_processes: 2        # 2 GPUs
rdzv_backend: static
same_network: true
```

---

## Key Technical Details

### Linear Patch Embedding Optimization (`--use_linear_patch`)
The default Qwen3-VL uses a `Conv3d` patch embedding. The `--use_linear_patch` flag replaces this with a Linear GEMM operation in-memory at runtime, achieving ~10× faster patch embedding with identical numerical results. Checkpoints are saved in Conv3d-compatible format for cross-compatibility.

### Shape-Aware Checkpoint Loading
`train.py` includes `_load_checkpoint_with_reshape()` which automatically handles Conv3d ↔ Linear weight reshaping when loading checkpoints. This means checkpoints saved with either format load correctly regardless of the current `--use_linear_patch` setting.

### Dummy Batch Fallback
For DDP synchronization, the training loop includes a dummy batch fallback mechanism that keeps all GPUs synchronized even when one worker encounters a bad batch, preventing hangs.

---

## Suggested Improvements

The following improvements are recommended for future iterations. **None of these change the core training logic.**

### Training Script
| # | Issue | Status | Notes |
|---|-------|--------|-------|
| 1 | WandB API key hardcoded in `run_training.sh` | kept as-is | intentional — key remains in script |
| 2 | `model_path`, `data_path` hardcoded | **applied** | now read from `$MODEL_PATH` / `$DATA_PATH` env vars with defaults |
| 3 | Echo printed "Frames per episode: 3" but flag was `4` | **applied** | echo now matches `--frames_per_episode 4` |
| 4 | No stdout/stderr capture | **applied** | output piped to `tee logs/train_<timestamp>.log` |
| 5 | `--resume_from_checkpoint` always hardcoded | **applied** | conditional on `$RESUME_CKPT` env var; empty = fresh start |
| 6 | All runs share one flat checkpoint directory | **applied** | checkpoints now saved to `checkpoints/$WANDB_NAME/` |

### Inference Scripts
| # | Issue | Suggestion |
|---|-------|------------|
| 7 | Dataset root and `dataset_stats.json` paths are hardcoded inside all 4 scripts | Add `--data_path` and `--stats_path` CLI args (matching train script pattern) |
| 8 | Each script runs on a single random episode only | Add `--num_samples N` to evaluate multiple episodes and report aggregate metrics (mean L1 error, token accuracy) |
| 9 | Results only printed to console | Add `--output_json results.json` to persist predictions + ground truth for offline analysis |
| 10 | `inference_analysis.py` loads both models simultaneously | Load Model A → run → unload → load Model B → run, then compare — halves peak VRAM usage |
| 11 | Episode selection is random with no seed | Add `--seed` arg (default 42) for reproducible evaluation |
| 12 | All scripts default to CUDA device 0, no selection | Add `--device cuda:N` arg consistent with `CUDA_VISIBLE_DEVICES` pattern |
