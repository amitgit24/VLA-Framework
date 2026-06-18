#!/usr/bin/env python3
"""
QWEN Pretrain Inference — Type 1: Standard Single-Sample Inference
===================================================================
PURPOSE
-------
Load one random frame from a dataset, feed it into a QWEN pretrain checkpoint,
and display the predicted robot action alongside the ground truth.  Use this
as a quick sanity check immediately after training to answer:
  "Is this checkpoint producing sensible robot actions?"

WHAT IT SHOWS
-------------
  - The camera images the model sees
  - The instruction and state tokens fed to the model
  - Ground truth action tokens (what the dataset says should happen)
  - Predicted action tokens (what the model actually outputs)
  - Token accuracy: fraction of predicted BPE tokens that match ground truth
  - Decoded joint-angle values for both GT and prediction (human-readable)

WHEN TO USE
-----------
  - After every major checkpoint save during pretraining
  - When debugging a new dataset to see if actions are being encoded correctly
  - When comparing two models on a single held-out frame

HOW TO RUN
----------
  # Random val-split frame from the RoboTwin dataset
  python inference/qwen_analysis/inference_single_sample.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --data_path /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --dataset_type action \
      --split val

  # Save the input camera images to disk for inspection
  python inference/qwen_analysis/inference_single_sample.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --data_path /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --save_images

OUTPUT FORMAT
-------------
  ============================================================
  INPUT
    Episode : chunk_00/episode_00123.parquet  frame 47
    Cameras : 3 image(s) loaded
    Instruction: "Pick up the red block and place it..."
    State tokens: 145 231 88 ...  (14 dims, binned 0–255)
  GROUND TRUTH ACTIONS  (14 dims × 16 steps)
    Fast token IDs: [342, 891, 127, ...]
    Joint values  : [[-0.12, 0.34, ...], ...]
  PREDICTION
    Fast token IDs: [340, 889, 130, ...]
    Joint values  : [[-0.11, 0.33, ...], ...]
  METRICS
    Token accuracy  : 78.5%
    Action MSE      : 0.0042
  ============================================================

NOTES
-----
  - chunk_size is fixed at 16 to match pretrain training convention.
  - Images are loaded from the 'videos/' directory using decord.
  - RoboTwin videos have R↔B channels swapped; this is corrected automatically.
  - dataset_stats.json must exist at the dataset root for state normalization.
"""

import argparse
import json
import os
import random
import sys
import zlib

import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# Allow src/ imports when running from the project root
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:
    from tokenizer.action_processor import UniversalActionProcessor
    _ACTION_PROC_AVAILABLE = True
except ImportError:
    _ACTION_PROC_AVAILABLE = False
    print("[WARN] UniversalActionProcessor not found — action decoding disabled.")

try:
    from decord import VideoReader, cpu as decord_cpu
    _DECORD = True
except ImportError:
    _DECORD = False
    print("[WARN] decord not available — image loading may fail.")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE   = 16          # pretrain training convention
CAMERAS      = [           # RoboTwin camera order (matches training)
    "observation.images.cam_high",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]
ROBOTWIN_RB_SWAP = True    # RoboTwin videos stored as BGR; swap at load time


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_stats(dataset_root: str) -> dict:
    path = os.path.join(dataset_root, "dataset_stats.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _encode_state(state: np.ndarray, stats: dict, dataset_name: str) -> str:
    """Normalize state with p01/p99 stats → bin to 0-255 → space-joined string."""
    ds_stats = stats.get(dataset_name, stats)
    s_stats  = ds_stats.get("state", {})
    if s_stats:
        p01  = np.array(s_stats["p01"], dtype=np.float32)
        p99  = np.array(s_stats["p99"], dtype=np.float32)
        denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
        normed = np.clip(2.0 * (state - p01) / denom - 1.0, -1.0, 1.0)
    else:
        normed = np.clip(state, -1.0, 1.0)
    bins = np.round((normed + 1.0) / 2.0 * 255).astype(int)
    return " ".join(map(str, bins.tolist()))


def _normalize_action(action_chunk: np.ndarray, stats: dict, dataset_name: str) -> np.ndarray:
    """Normalize action chunk [T, D] with p01/p99 to [-1, 1]."""
    ds_stats = stats.get(dataset_name, stats)
    a_stats  = ds_stats.get("action", {})
    if not a_stats:
        return action_chunk
    p01  = np.array(a_stats["p01"], dtype=np.float32)
    p99  = np.array(a_stats["p99"], dtype=np.float32)
    denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
    return np.clip(2.0 * (action_chunk - p01) / denom - 1.0, -1.0, 1.0)


def _load_frame(data_root: str, split: str, val_ratio: float):
    """Pick a random parquet frame from the correct split."""
    import pandas as pd
    import glob

    files = sorted(glob.glob(os.path.join(data_root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .parquet files in {data_root}/data/")

    # Deterministic train/val split by adler32 hash of filename (matches training)
    if split in ("train", "val"):
        bucket = "val" if split == "val" else "train"
        files = [f for f in files
                 if (zlib.adler32(os.path.basename(f).encode()) % 100) < int(val_ratio * 100)
                 == (bucket == "val")]
        if not files:
            raise ValueError(f"No files found for split='{split}' (val_ratio={val_ratio})")

    fp = random.choice(files)
    df = pd.read_parquet(fp)
    max_start = max(0, len(df) - CHUNK_SIZE)
    idx       = random.randint(0, max_start)

    # Extract episode index from filename for video lookup
    fname = os.path.basename(fp)  # episode_YYYYY.parquet
    chunk = os.path.basename(os.path.dirname(fp))  # chunk_XX

    try:
        ep_str = fname.split("_")[1].split(".")[0]
        ep_idx = int(ep_str)
    except Exception:
        ep_str  = "00000"
        ep_idx  = 0

    return fp, df, idx, chunk, ep_str, ep_idx


def _load_images(dataset_root: str, chunk: str, ep_str: str, frame_idx: int) -> list:
    """Load one frame from each available camera via decord."""
    images = []
    if not _DECORD:
        return images

    vid_root = os.path.join(dataset_root, "videos")
    for cam in CAMERAS:
        vid_path = os.path.join(vid_root, cam, chunk, f"episode_{ep_str}.mp4")
        if not os.path.exists(vid_path):
            continue
        try:
            vr    = VideoReader(vid_path, ctx=decord_cpu(0))
            fidx  = min(frame_idx, len(vr) - 1)
            arr   = vr[fidx].asnumpy()
            if ROBOTWIN_RB_SWAP:
                arr = arr[:, :, ::-1].copy()    # BGR → RGB correction
            images.append(Image.fromarray(arr))
        except Exception as e:
            print(f"  [WARN] Could not load {vid_path}: {e}")
    return images


def _decode_tokens(out_ids, mapping_anchor: int, action_processor) -> tuple:
    """Map Qwen output IDs → fast token IDs → decoded action values."""
    fast_ids = []
    for tok in out_ids:
        tok = tok.item()
        fid = mapping_anchor - tok
        if 0 <= fid < 8192:
            fast_ids.append(fid)
        elif fast_ids:
            break

    decoded = None
    if fast_ids and action_processor:
        try:
            decoded = action_processor.decode(
                [fast_ids], time_horizon=CHUNK_SIZE, action_dim=14
            )
        except Exception:
            pass
    return fast_ids, decoded


# ---------------------------------------------------------------------------
# Main inference class
# ---------------------------------------------------------------------------

class QwenSingleSampleInference:
    def __init__(self, checkpoint_path: str, tokenizer_path: str | None = None):
        print(f"Loading model from {checkpoint_path} ...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            checkpoint_path, trust_remote_code=True
        )

        # Mapping anchor: used to convert Qwen token IDs ↔ BPE action IDs
        self.mapping_anchor = len(self.processor.tokenizer) - 1 - 200

        # Load action processor for decoding
        self.action_processor = None
        if _ACTION_PROC_AVAILABLE:
            tok_path = tokenizer_path or os.path.join(_SRC, "tokenizer")
            try:
                self.action_processor = UniversalActionProcessor.from_pretrained(tok_path)
                print("  Action processor loaded.")
            except Exception as e:
                print(f"  [WARN] Action processor load failed: {e}")

    def run(self, data_path: str, split: str = "val",
            val_ratio: float = 0.15, save_images: bool = False,
            out_dir: str = "debug_inference_images"):

        dataset_name = os.path.basename(data_path.rstrip("/"))
        stats        = _load_stats(data_path)

        # ── 1. Load a random frame ────────────────────────────────────────
        fp, df, idx, chunk, ep_str, ep_idx = _load_frame(data_path, split, val_ratio)
        print(f"\n  Episode : {chunk}/episode_{ep_str}.parquet  frame {idx}")

        row = df.iloc[idx]

        # ── 2. State ──────────────────────────────────────────────────────
        raw_state = row.get("observation.state", row.get("state", None))
        state_str = ""
        if raw_state is not None:
            state_arr = np.array(raw_state, dtype=np.float32)
            state_str = _encode_state(state_arr, stats, dataset_name)

        # ── 3. Instruction ────────────────────────────────────────────────
        instruction = "Do the task."
        for col in ("instruction", "language_annotation"):
            val = row.get(col)
            if val is not None:
                instruction = str(val[0] if isinstance(val, (list, np.ndarray)) else val)
                break

        # ── 4. Ground truth actions ───────────────────────────────────────
        gt_rows = df.iloc[idx: idx + CHUNK_SIZE]
        gt_actions = []
        for _, r in gt_rows.iterrows():
            a = r.get("action", r.get("actions", None))
            if a is not None:
                gt_actions.append(np.array(a, dtype=np.float32))
        while len(gt_actions) < CHUNK_SIZE:
            gt_actions.append(gt_actions[-1] if gt_actions else np.zeros(14))
        gt_chunk = np.array(gt_actions)                  # [CHUNK_SIZE, action_dim]
        gt_norm  = _normalize_action(gt_chunk, stats, dataset_name)

        gt_fast_ids = []
        if self.action_processor:
            try:
                gt_str       = self.action_processor.encode_to_string(gt_norm)[0]
                gt_fast_ids  = self.action_processor.bpe_tokenizer.encode(
                    gt_str, add_special_tokens=False
                )
            except Exception:
                pass

        # ── 5. Images ─────────────────────────────────────────────────────
        images = _load_images(data_path, chunk, ep_str, idx)
        print(f"  Cameras : {len(images)} image(s) loaded")

        if save_images and images:
            os.makedirs(out_dir, exist_ok=True)
            for i, img in enumerate(images):
                p = os.path.join(out_dir, f"single_{ep_str}_cam{i}.jpg")
                img.save(p)
                print(f"  Saved   : {p}")

        # ── 6. Build prompt and run model ─────────────────────────────────
        prompt = instruction
        if state_str:
            prompt += f" state : {state_str}"
        prompt += " [Robot action]"

        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_input],
            images=images if images else None,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )

        prompt_len = inputs["input_ids"].shape[1]
        out_ids    = generated[0][prompt_len:]
        pred_fast_ids, pred_decoded = _decode_tokens(
            out_ids, self.mapping_anchor, self.action_processor
        )

        # ── 7. Metrics ────────────────────────────────────────────────────
        n     = min(len(gt_fast_ids), len(pred_fast_ids))
        acc   = sum(g == p for g, p in zip(gt_fast_ids[:n], pred_fast_ids[:n])) / max(n, 1)
        mse   = None
        if pred_decoded is not None and gt_chunk is not None:
            pred_arr = np.array(pred_decoded[0]) if hasattr(pred_decoded[0], '__len__') else pred_decoded
            if pred_arr.shape == gt_chunk.shape:
                mse = float(np.mean((pred_arr - gt_chunk) ** 2))

        # ── 8. Print report ───────────────────────────────────────────────
        print("\n" + "=" * 62)
        print("INPUT")
        print(f"  Episode    : {chunk}/episode_{ep_str}.parquet  frame {idx}")
        print(f"  Instruction: {instruction[:80]}")
        print(f"  State bins : {state_str[:60] or '(none)'} ...")
        print("-" * 62)
        print("GROUND TRUTH ACTIONS")
        print(f"  Fast IDs ({len(gt_fast_ids)} tokens): {gt_fast_ids[:12]} ...")
        if gt_chunk is not None:
            print(f"  Joint values (first step): {gt_chunk[0].round(3).tolist()}")
        print("-" * 62)
        print("PREDICTION")
        print(f"  Fast IDs ({len(pred_fast_ids)} tokens): {pred_fast_ids[:12]} ...")
        if pred_decoded is not None:
            arr = np.array(pred_decoded)
            print(f"  Joint values (first step): {arr.flat[:14].round(3).tolist()}")
        print("-" * 62)
        print("METRICS")
        print(f"  Token accuracy : {acc * 100:.1f}%  ({n} tokens compared)")
        if mse is not None:
            print(f"  Action MSE     : {mse:.6f}")
        print("=" * 62 + "\n")

        return {
            "token_accuracy": acc,
            "action_mse": mse,
            "gt_fast_ids": gt_fast_ids,
            "pred_fast_ids": pred_fast_ids,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="QWEN pretrain single-sample inference with GT comparison."
    )
    p.add_argument("--checkpoint",    required=True,  help="Path to checkpoint directory")
    p.add_argument("--data_path",     required=True,  help="Dataset root (contains data/ and videos/)")
    p.add_argument("--dataset_type",  default="action", choices=["action", "subtask"])
    p.add_argument("--split",         default="val",    choices=["train", "val", "all"])
    p.add_argument("--val_ratio",     default=0.15,     type=float)
    p.add_argument("--save_images",   action="store_true", help="Save input frames to disk")
    p.add_argument("--out_dir",       default="debug_inference_images")
    p.add_argument("--tokenizer_path", default=None,   help="Override path to src/tokenizer/")
    args = p.parse_args()

    pipeline = QwenSingleSampleInference(args.checkpoint, args.tokenizer_path)
    pipeline.run(
        data_path=args.data_path,
        split=args.split,
        val_ratio=args.val_ratio,
        save_images=args.save_images,
        out_dir=args.out_dir,
    )
