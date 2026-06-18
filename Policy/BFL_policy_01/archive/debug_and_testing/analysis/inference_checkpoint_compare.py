#!/usr/bin/env python3
"""
QWEN Pretrain Inference — Type 5: Checkpoint A/B Comparison
============================================================
PURPOSE
-------
Load two QWEN pretrain checkpoints (e.g. step-15000 vs step-30000), run both
on the same set of N random validation frames, and produce a side-by-side
comparison of their action prediction quality.

This answers: "Which checkpoint should I hand off to KI training — is 30k steps
better than 15k, or did the model overfit?"

WHAT IT COMPARES
----------------
  Per checkpoint, on the same N frames:
    - Token accuracy       : fraction of predicted BPE tokens matching GT
    - Action MSE           : mean squared error of decoded joint values vs GT
    - Drift rate           : fraction of frames where model produces <4 action tokens
    - Mean token count     : how many action tokens were generated on average
    - Per-dimension errors : which joints are best/worst predicted

  Then a WINNER recommendation based on token accuracy + MSE.

WHEN TO USE
-----------
  - Choosing between checkpoints before starting KI training
  - After resuming training to check if the resumed run improved on the
    pre-resume checkpoint
  - Comparing two training runs with different hyperparameters

HOW TO RUN
----------
  python inference/qwen_analysis/inference_checkpoint_compare.py \
      --checkpoint_a checkpoints/QWEN_pretraining_checkpoint/checkpoint-15000 \
      --checkpoint_b checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --data_path /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --num_samples 50 \
      --out_dir compare_output/

OUTPUT
------
  Console:
    ─────────────────────────────────────────────────────────────
    CHECKPOINT A  checkpoint-15000        checkpoint-30000
    ─────────────────────────────────────────────────────────────
    Token accuracy          62.4%                  78.1%
    Action MSE              0.00714                0.00391
    Drift rate              8.0%                   2.0%
    Mean token count        41.2                   46.8
    ─────────────────────────────────────────────────────────────
    WINNER: checkpoint-30000 (better on 3/3 metrics)
    ─────────────────────────────────────────────────────────────

  compare_output/
    results_ckpt_a.json    — per-sample metrics for checkpoint A
    results_ckpt_b.json    — per-sample metrics for checkpoint B
    summary.txt            — the comparison table above
    per_dim_mse.npy        — [2, 14] per-dim MSE for [ckpt_a, ckpt_b]

NOTES
-----
  - Both checkpoints are loaded and evaluated on the same fixed random seed
    (--seed) so they see identical samples.
  - Loading two large models sequentially — if VRAM is tight, they are loaded
    one at a time (ckpt_a evaluated fully, then freed, then ckpt_b loaded).
  - chunk_size=16 fixed to match pretrain training convention.
  - --num_samples 20 is fast (~5 min); 100 gives more reliable statistics.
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

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:
    from tokenizer.action_processor import UniversalActionProcessor
    _ACTION_PROC_AVAILABLE = True
except ImportError:
    _ACTION_PROC_AVAILABLE = False
    print("[WARN] UniversalActionProcessor not found — MSE metrics disabled.")

try:
    from decord import VideoReader, cpu as decord_cpu
    _DECORD = True
except ImportError:
    _DECORD = False

CHUNK_SIZE = 16
CAMERAS = [
    "observation.images.cam_high",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]


# ---------------------------------------------------------------------------
# Helpers (shared with other inference files)
# ---------------------------------------------------------------------------

def _load_stats(dataset_root: str) -> dict:
    path = os.path.join(dataset_root, "dataset_stats.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _encode_state(state: np.ndarray, stats: dict, dataset_name: str) -> str:
    ds   = stats.get(dataset_name, stats)
    ss   = ds.get("state", {})
    if ss:
        p01   = np.array(ss["p01"], dtype=np.float32)
        p99   = np.array(ss["p99"], dtype=np.float32)
        denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
        normed = np.clip(2.0 * (state - p01) / denom - 1.0, -1.0, 1.0)
    else:
        normed = np.clip(state, -1.0, 1.0)
    return " ".join(map(str, np.round((normed + 1.0) / 2.0 * 255).astype(int).tolist()))


def _normalize_action(chunk: np.ndarray, stats: dict, dataset_name: str) -> np.ndarray:
    ds   = stats.get(dataset_name, stats)
    astat = ds.get("action", {})
    if not astat:
        return chunk
    p01   = np.array(astat["p01"], dtype=np.float32)
    p99   = np.array(astat["p99"], dtype=np.float32)
    denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
    return np.clip(2.0 * (chunk - p01) / denom - 1.0, -1.0, 1.0)


def _sample_frames(data_path: str, n: int, split: str, val_ratio: float, seed: int) -> list:
    """Return a fixed list of (parquet_path, frame_idx) tuples."""
    import glob
    import pandas as pd

    rng   = random.Random(seed)
    files = sorted(glob.glob(os.path.join(data_path, "data", "**", "*.parquet"), recursive=True))
    if split in ("train", "val"):
        files = [f for f in files
                 if (zlib.adler32(os.path.basename(f).encode()) % 100 < int(val_ratio * 100))
                 == (split == "val")]
    if not files:
        raise FileNotFoundError(f"No parquet files for split='{split}' in {data_path}")

    samples = []
    attempts = 0
    while len(samples) < n and attempts < n * 10:
        fp = rng.choice(files)
        try:
            df  = pd.read_parquet(fp)
            idx = rng.randint(0, max(0, len(df) - CHUNK_SIZE))
            samples.append((fp, idx, df))
        except Exception:
            pass
        attempts += 1
    return samples[:n]


def _load_images_for(data_path: str, chunk: str, ep_str: str, frame_idx: int) -> list:
    if not _DECORD:
        return []
    images   = []
    vid_root = os.path.join(data_path, "videos")
    for cam in CAMERAS:
        vp = os.path.join(vid_root, cam, chunk, f"episode_{ep_str}.mp4")
        if not os.path.exists(vp):
            continue
        try:
            vr  = VideoReader(vp, ctx=decord_cpu(0))
            arr = vr[min(frame_idx, len(vr)-1)].asnumpy()[:, :, ::-1].copy()
            images.append(Image.fromarray(arr))
        except Exception:
            pass
    return images


def _decode_tokens(out_ids, mapping_anchor: int, action_processor) -> tuple:
    fast_ids = []
    for tok in out_ids:
        fid = mapping_anchor - tok.item()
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
# Evaluation runner — evaluates ONE checkpoint on the shared sample list
# ---------------------------------------------------------------------------

def _evaluate_checkpoint(
    ckpt_path: str,
    samples: list,
    data_path: str,
    stats: dict,
    dataset_name: str,
    action_processor,
    tokenizer_path: str | None,
) -> list:
    """
    Run checkpoint on all samples and return per-sample metrics dicts.
    The checkpoint is fully unloaded from GPU after evaluation.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Evaluating {os.path.basename(ckpt_path)} ...")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        ckpt_path, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True,
    )
    model.eval()
    processor      = AutoProcessor.from_pretrained(ckpt_path, trust_remote_code=True)
    mapping_anchor = len(processor.tokenizer) - 1 - 200

    results = []
    for i, (fp, idx, df) in enumerate(samples):
        fname  = os.path.basename(fp)
        chunk  = os.path.basename(os.path.dirname(fp))
        ep_str = fname.split("_")[1].split(".")[0] if "_" in fname else "00000"
        row    = df.iloc[idx]

        # State + instruction
        raw_state = row.get("observation.state", row.get("state", None))
        state_str = _encode_state(np.array(raw_state, dtype=np.float32), stats, dataset_name) \
                    if raw_state is not None else ""
        instruction = "Do the task."
        for col in ("instruction", "language_annotation"):
            v = row.get(col)
            if v is not None:
                instruction = str(v[0] if isinstance(v, (list, np.ndarray)) else v)
                break

        # GT action chunk
        gt_rows = df.iloc[idx: idx + CHUNK_SIZE]
        gt_acts = []
        for _, r in gt_rows.iterrows():
            a = r.get("action", r.get("actions", None))
            gt_acts.append(np.array(a, dtype=np.float32) if a is not None else np.zeros(14))
        while len(gt_acts) < CHUNK_SIZE:
            gt_acts.append(gt_acts[-1])
        gt_chunk = np.array(gt_acts)

        # GT tokens
        gt_norm = _normalize_action(gt_chunk, stats, dataset_name)
        gt_fast_ids = []
        if action_processor:
            try:
                s = action_processor.encode_to_string(gt_norm)[0]
                gt_fast_ids = action_processor.bpe_tokenizer.encode(s, add_special_tokens=False)
            except Exception:
                pass

        # Images
        images = _load_images_for(data_path, chunk, ep_str, idx)

        # Build prompt + run
        prompt  = f"{instruction} state : {state_str} [Robot action]"
        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text_in  = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text_in], images=images if images else None, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=128,
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )

        prompt_len    = inputs["input_ids"].shape[1]
        out_ids       = gen[0][prompt_len:]
        fast_ids, dec = _decode_tokens(out_ids, mapping_anchor, action_processor)

        n   = min(len(gt_fast_ids), len(fast_ids))
        acc = sum(g == p for g, p in zip(gt_fast_ids[:n], fast_ids[:n])) / max(n, 1)

        mse     = None
        dim_mse = None
        if dec is not None:
            pred_arr = np.array(dec).reshape(CHUNK_SIZE, -1)
            if pred_arr.shape == gt_chunk.shape:
                mse     = float(np.mean((pred_arr - gt_chunk) ** 2))
                dim_mse = np.mean((pred_arr - gt_chunk) ** 2, axis=0).tolist()

        is_drift = len(fast_ids) < 4
        results.append({
            "sample_id":    i,
            "parquet":      fp,
            "frame_idx":    idx,
            "token_acc":    acc,
            "n_tokens":     len(fast_ids),
            "mse":          mse,
            "dim_mse":      dim_mse,
            "drift":        is_drift,
        })

        acc_pct = acc * 100
        print(f"    [{i+1:3d}/{len(samples)}] acc={acc_pct:5.1f}% | "
              f"tokens={len(fast_ids):3d} | "
              f"mse={mse:.4f}" if mse else
              f"    [{i+1:3d}/{len(samples)}] acc={acc_pct:5.1f}% | tokens={len(fast_ids):3d} | mse=N/A")

    # Free VRAM
    del model
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Aggregate + compare
# ---------------------------------------------------------------------------

def _aggregate(results: list) -> dict:
    accs   = [r["token_acc"] for r in results]
    mses   = [r["mse"]       for r in results if r["mse"] is not None]
    drifts = [r["drift"]     for r in results]
    ntoks  = [r["n_tokens"]  for r in results]

    dim_mses = [r["dim_mse"] for r in results if r["dim_mse"] is not None]
    mean_dim = np.mean(dim_mses, axis=0).tolist() if dim_mses else None

    return {
        "token_accuracy": float(np.mean(accs)),
        "action_mse":     float(np.mean(mses)) if mses else None,
        "drift_rate":     float(np.mean(drifts)),
        "mean_token_count": float(np.mean(ntoks)),
        "per_dim_mse":    mean_dim,
    }


def _compare_and_print(name_a: str, name_b: str, agg_a: dict, agg_b: dict, out_dir: str):
    # Determine winner on 3 main metrics
    wins_a = wins_b = 0
    if agg_a["token_accuracy"] > agg_b["token_accuracy"]:
        wins_a += 1
    elif agg_b["token_accuracy"] > agg_a["token_accuracy"]:
        wins_b += 1

    if agg_a["action_mse"] is not None and agg_b["action_mse"] is not None:
        if agg_a["action_mse"] < agg_b["action_mse"]:
            wins_a += 1
        elif agg_b["action_mse"] < agg_a["action_mse"]:
            wins_b += 1

    if agg_a["drift_rate"] < agg_b["drift_rate"]:
        wins_a += 1
    elif agg_b["drift_rate"] < agg_a["drift_rate"]:
        wins_b += 1

    winner = name_a if wins_a > wins_b else (name_b if wins_b > wins_a else "TIE")

    def fmt(val, is_pct=False, lower_better=False):
        if val is None:
            return "N/A"
        s = f"{val*100:.1f}%" if is_pct else f"{val:.5f}"
        return s

    rows = [
        ("Token accuracy",    fmt(agg_a["token_accuracy"], is_pct=True),
                               fmt(agg_b["token_accuracy"], is_pct=True)),
        ("Action MSE",         fmt(agg_a["action_mse"]),    fmt(agg_b["action_mse"])),
        ("Drift rate",         fmt(agg_a["drift_rate"], is_pct=True),
                               fmt(agg_b["drift_rate"], is_pct=True)),
        ("Mean token count",   f"{agg_a['mean_token_count']:.1f}",
                               f"{agg_b['mean_token_count']:.1f}"),
    ]

    label_w = 22
    col_w   = max(len(name_a), len(name_b), 20) + 2
    sep     = "-" * (label_w + col_w * 2 + 4)

    lines = [
        "\n" + sep,
        f"{'METRIC':<{label_w}}  {name_a:<{col_w}}{name_b}",
        sep,
    ]
    for label, va, vb in rows:
        lines.append(f"  {label:<{label_w-2}}{va:<{col_w}}{vb}")
    lines += [
        sep,
        f"  WINNER: {winner}  ({max(wins_a, wins_b)}/3 metrics)",
        sep + "\n",
    ]

    report = "\n".join(lines)
    print(report)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(report)

    # Per-dim MSE
    dim_data = []
    if agg_a["per_dim_mse"]:
        dim_data.append(agg_a["per_dim_mse"])
    if agg_b["per_dim_mse"]:
        dim_data.append(agg_b["per_dim_mse"])
    if dim_data:
        np.save(os.path.join(out_dir, "per_dim_mse.npy"), np.array(dim_data))

    return winner


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="QWEN pretrain checkpoint A/B comparison on the same held-out samples."
    )
    p.add_argument("--checkpoint_a", required=True, help="First checkpoint path (e.g. step-15000)")
    p.add_argument("--checkpoint_b", required=True, help="Second checkpoint path (e.g. step-30000)")
    p.add_argument("--data_path",    required=True, help="Dataset root with data/ and videos/")
    p.add_argument("--num_samples",  default=50,  type=int, help="Number of frames to evaluate")
    p.add_argument("--split",        default="val", choices=["train", "val", "all"])
    p.add_argument("--val_ratio",    default=0.15,  type=float)
    p.add_argument("--seed",         default=42,    type=int,
                   help="Random seed — both checkpoints see the same frames")
    p.add_argument("--out_dir",      default="compare_output")
    p.add_argument("--tokenizer_path", default=None)
    args = p.parse_args()

    dataset_name = os.path.basename(args.data_path.rstrip("/"))
    stats        = _load_stats(args.data_path)
    tok_path     = args.tokenizer_path or os.path.join(_SRC, "tokenizer")

    action_processor = None
    if _ACTION_PROC_AVAILABLE:
        try:
            action_processor = UniversalActionProcessor.from_pretrained(tok_path)
        except Exception as e:
            print(f"[WARN] Action processor load failed: {e}")

    # Build the shared sample list (same seed → same frames for both checkpoints)
    print(f"Sampling {args.num_samples} frames (seed={args.seed}, split={args.split}) ...")
    samples = _sample_frames(args.data_path, args.num_samples, args.split, args.val_ratio, args.seed)
    print(f"  Loaded {len(samples)} samples.")

    # Evaluate A
    results_a = _evaluate_checkpoint(
        args.checkpoint_a, samples, args.data_path,
        stats, dataset_name, action_processor, args.tokenizer_path
    )

    # Evaluate B
    results_b = _evaluate_checkpoint(
        args.checkpoint_b, samples, args.data_path,
        stats, dataset_name, action_processor, args.tokenizer_path
    )

    # Save raw results
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results_ckpt_a.json"), "w") as f:
        json.dump(results_a, f, indent=2, default=str)
    with open(os.path.join(args.out_dir, "results_ckpt_b.json"), "w") as f:
        json.dump(results_b, f, indent=2, default=str)

    # Aggregate and compare
    agg_a = _aggregate(results_a)
    agg_b = _aggregate(results_b)

    name_a = os.path.basename(args.checkpoint_a.rstrip("/"))
    name_b = os.path.basename(args.checkpoint_b.rstrip("/"))

    winner = _compare_and_print(name_a, name_b, agg_a, agg_b, args.out_dir)
    print(f"Results saved to: {args.out_dir}/")
