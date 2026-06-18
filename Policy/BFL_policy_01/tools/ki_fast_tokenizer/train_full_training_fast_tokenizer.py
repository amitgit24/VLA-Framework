#!/usr/bin/env python3
"""
KI FAST Tokenizer Training
==========================
Trains a BPE-over-DCT (FAST) tokenizer specifically on KI training data
(Robotwin, Cobot_magic_dataset, Split_aloha_dataset). This script is the
KI-data equivalent of behavior-1k-solution/scripts/train_fast_tokenizer.py.

Key differences from the behavior script:
  - 14-dim actions (not 22-dim)
  - delta_mask = [T]*6 + [F] + [T]*6 + [F]  (arm=delta, gripper=absolute)
  - Per-embodiment q01/q99 normalization so each robot's joint ranges
    are independently mapped to [-1, 1] before pooling
  - Uses UniversalActionProcessor.fit() from src/tokenizer/action_processor.py
    directly — no dependency on physical-intelligence/fast

Encoding convention (matches full_training_dataset.py after correction):
    state(t)       = action(t)               [fallback if observation.state absent]
    chunk_abs[i]   = action(t+1+i)           i = 0..chunk_size-1
    delta[i, d]    = chunk_abs[i,d] - state(t,d)   if delta_mask[d]  (arm)
                   = chunk_abs[i,d]                 if not delta_mask[d] (gripper)
    normed[i, d]   = clip(delta, q01[d], q99[d]) mapped to [-1, 1]

Outputs
-------
  src/tokenizer/tokenizer.json          (replaces existing BPE)
  src/tokenizer/processor_config.json   (updated scale / min_token)
  tools/ki_fast_tokenizer/<name>/fast_q01.npy   [14]
  tools/ki_fast_tokenizer/<name>/fast_q99.npy   [14]
  <DATASET_ROOT>/<name>/norm_stats_delta/fast_q01.npy  (auto-discovered by full_training_dataset)
  <DATASET_ROOT>/<name>/norm_stats_delta/fast_q99.npy

Run
---
  # dry run — 5 parquet files per embodiment
  python tools/ki_fast_tokenizer/train_full_training_fast_tokenizer.py --max_files 5

  # full run
  python tools/ki_fast_tokenizer/train_full_training_fast_tokenizer.py

  # custom root
  python tools/ki_fast_tokenizer/train_full_training_fast_tokenizer.py \
      --root /data/post_training/Full_training_dataset/Dataset_Subtask
"""

import argparse
import glob
import json
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Resolve src/ on the path so we can import UniversalActionProcessor
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from tokenizer.action_processor import UniversalActionProcessor  # noqa: E402
# Canonical gripper convention: 0 = CLOSED, 1 = OPEN. Cobot/Split_aloha ship
# with 1 = closed/0 = open and Split_aloha's action col is 26-dim — both
# corrections live in src.data._gripper_convention so that this trainer, the
# Cholesky generator, and the runtime loader stay in lock-step.
from data._gripper_convention import (  # noqa: E402
    action_column_name,
    canonicalise,
)

# ---------------------------------------------------------------------------
# Constants — must match full_training_dataset.py
# ---------------------------------------------------------------------------
DATASETS = ["RoboTwin", "Cobot_magic_dataset", "Split_aloha_dataset"]
ACTION_DIM = 14
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)

DEFAULT_DATASET_ROOT = "/data/post_training/Full_training_dataset/Dataset_Subtask"
DEFAULT_TOKENIZER_OUT = os.path.join(_SRC_DIR, "tokenizer")


# ---------------------------------------------------------------------------
# Parquet helpers (mirrors compute_per_embodiment_cholesky.py)
# ---------------------------------------------------------------------------

def discover_parquets(root: str) -> list:
    return sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))


def safe_parse_action(v) -> Optional[np.ndarray]:
    if v is None:
        return None
    if isinstance(v, (list, np.ndarray)):
        a = np.asarray(v, dtype=np.float32)
        return a if a.size > 0 else None
    if isinstance(v, str):
        import ast
        try:
            return np.asarray(ast.literal_eval(v), dtype=np.float32)
        except Exception:
            return None
    return None


def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int) -> np.ndarray:
    """[chunk_size, 14] delta target matching full_training_dataset._compute_action_trajectory.

    state(t)     = actions[start_t]             fallback when obs.state unavailable
    chunk_abs[i] = actions[start_t + 1 + i]
    target[i,d]  = chunk_abs[i,d] - state(t,d)  if DELTA_MASK[d]  (arm)
                 = chunk_abs[i,d]                otherwise          (gripper)
    """
    state = actions[start_t].astype(np.float32, copy=False)
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size].astype(np.float32, copy=False)
    target = chunk_abs.copy()
    target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
    return target  # [C, 14]


# ---------------------------------------------------------------------------
# Per-embodiment chunk extraction
# ---------------------------------------------------------------------------

def extract_delta_chunks(
    dataset_root: str,
    name: str,
    chunk_size: int,
    stride: int,
    max_chunks: int,
    max_files: Optional[int],
) -> tuple:
    """Return (chunks [N, C, 14], meta dict) for one embodiment."""
    folder = os.path.join(dataset_root, name)
    files = discover_parquets(folder)
    if not files:
        raise RuntimeError(f"No parquet files under {folder}/data/")
    # Shuffle before limiting so --max_files gives a representative random
    # sample rather than alphabetically-first episodes (which can be task-biased).
    rng = np.random.RandomState(42)
    rng.shuffle(files)
    if max_files:
        files = files[:max_files]

    # Per-dataset action source: `action` for RoboTwin/Cobot, `observation.state`
    # for Split_aloha (whose action col is 26-dim, not the canonical 14).
    action_col = action_column_name(name)

    all_chunks = []
    n_episodes = 0
    n_frames = 0

    for fp in tqdm(files, desc=f"  {name} [src={action_col}]", leave=False):
        try:
            df = pd.read_parquet(fp, columns=[action_col])
        except Exception:
            continue

        parsed = [safe_parse_action(r) for r in df[action_col].values]
        # Canonicalise gripper sign to 0=CLOSED/1=OPEN and enforce dim==14.
        parsed = [canonicalise(r, name) for r in parsed]
        parsed = [r for r in parsed if r is not None]
        if len(parsed) < chunk_size + 1:
            continue

        actions = np.stack(parsed)  # [T, 14] (canonical convention)
        n_episodes += 1
        n_frames += len(actions)

        for s in range(0, len(actions) - chunk_size, stride):
            all_chunks.append(build_delta_target(actions, s, chunk_size))
            if len(all_chunks) >= max_chunks:
                break
        if len(all_chunks) >= max_chunks:
            break

    if not all_chunks:
        raise RuntimeError(f"{name}: no usable delta chunks extracted")

    arr = np.stack(all_chunks).astype(np.float32)  # [N, C, 14]
    meta = {
        "name": name,
        "n_chunks": int(arr.shape[0]),
        "n_episodes": n_episodes,
        "n_frames": n_frames,
        "chunk_size": chunk_size,
        "stride": stride,
    }
    return arr, meta


# ---------------------------------------------------------------------------
# Per-embodiment quantile stats
# ---------------------------------------------------------------------------

def compute_fast_quantiles(chunks: np.ndarray) -> tuple:
    """Compute global q01 and q99 over all chunks and all timesteps, per dim.

    chunks: [N, C, 14]
    Returns: q01 [14], q99 [14]  — statistics are on the delta+absolute space
             (arm dims are deltas, gripper dims are absolute values).
    """
    flat = chunks.reshape(-1, chunks.shape[-1])  # [N*C, 14]
    q01 = np.percentile(flat, 1, axis=0).astype(np.float32)
    q99 = np.percentile(flat, 99, axis=0).astype(np.float32)
    return q01, q99


def normalize_chunks(chunks: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Clip delta chunks to [q01, q99] and map to [-1, 1].

    chunks: [N, C, 14]
    Returns: [N, C, 14] in [-1, 1]
    """
    normed = np.clip(chunks, q01, q99)
    denom = np.maximum(q99 - q01, 1e-6)
    normed = 2.0 * (normed - q01) / denom - 1.0
    return normed.astype(np.float32)


# ---------------------------------------------------------------------------
# Tokenizer training
# ---------------------------------------------------------------------------

def train_tokenizer(
    all_chunks: np.ndarray,
    scale: float,
    vocab_size: int,
    chunk_size: int,
) -> UniversalActionProcessor:
    """Train BPE-over-DCT on pooled normalized delta chunks.

    all_chunks: [N_total, C, 14]  — already normalized to [-1, 1]
    """
    print(f"\nTraining tokenizer on {len(all_chunks)} pooled chunks "
          f"(shape {all_chunks.shape}, vocab_size={vocab_size}, scale={scale})")
    action_data = [all_chunks[i] for i in range(len(all_chunks))]
    tokenizer = UniversalActionProcessor.fit(
        action_data=action_data,
        scale=scale,
        vocab_size=vocab_size,
        time_horizon=chunk_size,
        action_dim=ACTION_DIM,
    )
    print("Tokenizer training complete.")
    return tokenizer


# ---------------------------------------------------------------------------
# Compression stats
# ---------------------------------------------------------------------------

def report_compression(tokenizer: UniversalActionProcessor, sample_chunks: np.ndarray):
    """Print compression ratio and token-length distribution."""
    n = min(1000, len(sample_chunks))
    rng = np.random.RandomState(42)
    idxs = rng.choice(len(sample_chunks), size=n, replace=False)
    lengths = []
    for i in idxs:
        ids = tokenizer(sample_chunks[i][None])
        if isinstance(ids, list) and len(ids) > 0:
            lengths.append(len(ids[0]))
    if not lengths:
        print("  (no compression stats — encoding returned empty)")
        return
    lengths = np.array(lengths)
    H, D = sample_chunks.shape[1], sample_chunks.shape[2]
    ratio = (H * D) / np.mean(lengths)
    print(f"\nCompression stats (sample n={n}):")
    print(f"  Input size      : {H}×{D} = {H*D} values")
    print(f"  Mean tokens     : {np.mean(lengths):.1f}")
    print(f"  P99 tokens      : {np.percentile(lengths, 99):.0f}")
    print(f"  Compression     : {ratio:.2f}×")


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_stats(
    q01: np.ndarray,
    q99: np.ndarray,
    name: str,
    analysis_dir: str,
    dataset_root: str,
):
    """Write fast_q01.npy / fast_q99.npy to analysis dir and norm_stats_delta/."""
    os.makedirs(analysis_dir, exist_ok=True)
    np.save(os.path.join(analysis_dir, "fast_q01.npy"), q01)
    np.save(os.path.join(analysis_dir, "fast_q99.npy"), q99)

    norm_dir = os.path.join(dataset_root, name, "norm_stats_delta")
    os.makedirs(norm_dir, exist_ok=True)
    np.save(os.path.join(norm_dir, "fast_q01.npy"), q01)
    np.save(os.path.join(norm_dir, "fast_q99.npy"), q99)
    print(f"  Saved fast_q01/q99 → {norm_dir}/")


def save_tokenizer(tokenizer: UniversalActionProcessor, out_dir: str):
    """Overwrite src/tokenizer/ with the new BPE + processor_config.

    ProcessorMixin.save_pretrained() writes the action BPE under
    bpe_tokenizer/tokenizer.json, but FastActionTokenizer.load() expects
    the BPE at the root as tokenizer.json. After saving the full processor,
    we overwrite the root tokenizer.json with the BPE copy.
    """
    import shutil
    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save_pretrained(out_dir)

    bpe_src = os.path.join(out_dir, "bpe_tokenizer", "tokenizer.json")
    bpe_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(bpe_src):
        shutil.copy2(bpe_src, bpe_dst)
        print(f"  Copied bpe_tokenizer/tokenizer.json → tokenizer.json "
              f"({os.path.getsize(bpe_dst)//1024}KB)")
    else:
        raise FileNotFoundError(
            f"BPE tokenizer not found at {bpe_src}. "
            "save_pretrained() may have changed its output layout."
        )

    print(f"\nTokenizer saved to {out_dir}/")
    print(f"  Files: {sorted(os.listdir(out_dir))}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Train KI FAST tokenizer on 14-dim delta actions from KI datasets."
    )
    ap.add_argument("--root", default=DEFAULT_DATASET_ROOT,
                    help="Dataset_Subtask root (contains Robotwin/, Cobot_magic_dataset/, ...)")
    ap.add_argument("--datasets", nargs="*", default=DATASETS,
                    help="Embodiment subdirectory names to include")
    ap.add_argument("--chunk_size", type=int, default=30,
                    help="Action horizon (must match FM expert chunk_size)")
    ap.add_argument("--stride", type=int, default=5,
                    help="Sliding-window stride when building chunks")
    ap.add_argument("--max_chunks", type=int, default=50000,
                    help="Max chunks per embodiment")
    ap.add_argument("--max_files", type=int, default=None,
                    help="Cap parquet files per embodiment (dry-run shortcut)")
    ap.add_argument("--vocab_size", type=int, default=1024)
    ap.add_argument("--scale", type=float, default=10.0,
                    help="DCT coefficient scaling before quantization")
    ap.add_argument("--tokenizer_out", default=DEFAULT_TOKENIZER_OUT,
                    help="Directory to write tokenizer.json + processor_config.json")
    args = ap.parse_args()

    print("=" * 70)
    print("KI FAST Tokenizer Training")
    print(f"  root        : {args.root}")
    print(f"  datasets    : {args.datasets}")
    print(f"  chunk_size  : {args.chunk_size}")
    print(f"  stride      : {args.stride}")
    print(f"  max_chunks  : {args.max_chunks}")
    print(f"  vocab_size  : {args.vocab_size}")
    print(f"  scale       : {args.scale}")
    print(f"  tokenizer → : {args.tokenizer_out}")
    print("=" * 70)

    this_dir = os.path.dirname(os.path.abspath(__file__))
    all_normed = []
    all_meta = []

    for name in args.datasets:
        print(f"\n[{name}] extracting delta chunks …")
        chunks, meta = extract_delta_chunks(
            args.root, name, args.chunk_size, args.stride,
            args.max_chunks, args.max_files,
        )
        print(f"  chunks={chunks.shape}, episodes={meta['n_episodes']}, "
              f"frames={meta['n_frames']}")

        # Per-embodiment quantile stats on delta space
        q01, q99 = compute_fast_quantiles(chunks)
        print(f"  delta q01  (14 dims): {np.round(q01, 4).tolist()}")
        print(f"  delta q99  (14 dims): {np.round(q99, 4).tolist()}")
        print(f"  delta range per dim : {np.round(q99 - q01, 4).tolist()}")

        # Normalize to [-1, 1]
        normed = normalize_chunks(chunks, q01, q99)
        print(f"  normed min/max      : {normed.min():.4f} / {normed.max():.4f}")

        # Save stats
        analysis_dir = os.path.join(this_dir, name)
        save_stats(q01, q99, name, analysis_dir, args.root)

        meta["fast_q01"] = q01.tolist()
        meta["fast_q99"] = q99.tolist()
        with open(os.path.join(analysis_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        all_normed.append(normed)
        all_meta.append(meta)

    # Pool all embodiments
    pooled = np.concatenate(all_normed, axis=0)  # [N_total, C, 14]
    print(f"\nPooled {len(pooled)} chunks from {len(args.datasets)} embodiments")
    print(f"  pooled shape : {pooled.shape}")
    print(f"  pooled range : {pooled.min():.4f} / {pooled.max():.4f}  (expect ≈[-1,1])")

    # Per-dim coverage (should all be close to [-1, 1] after per-embodiment norm)
    flat = pooled.reshape(-1, ACTION_DIM)
    print(f"\nPer-dim coverage after pooling (should span ≈[-1, 1]):")
    for d in range(ACTION_DIM):
        tag = "arm  " if DELTA_MASK[d] else "grip "
        print(f"  dim {d:2d} ({tag}): "
              f"min={flat[:, d].min():+.3f}  max={flat[:, d].max():+.3f}  "
              f"mean={flat[:, d].mean():+.3f}  std={flat[:, d].std():.3f}")

    # Train tokenizer
    tokenizer = train_tokenizer(pooled, args.scale, args.vocab_size, args.chunk_size)

    # Compression report
    report_compression(tokenizer, pooled)

    # Save
    save_tokenizer(tokenizer, args.tokenizer_out)

    # Summary JSON
    summary = {
        "convention": "delta (arm=action_t+i - state_t, gripper=absolute)",
        "delta_mask": DELTA_MASK.tolist(),
        "action_dim": ACTION_DIM,
        "chunk_size": args.chunk_size,
        "vocab_size": args.vocab_size,
        "scale": args.scale,
        "datasets": [m["name"] for m in all_meta],
        "n_chunks_per_embodiment": {m["name"]: m["n_chunks"] for m in all_meta},
        "n_chunks_total": int(pooled.shape[0]),
        "normalization": "per-embodiment global q01/q99 on delta space → [-1, 1]",
    }
    summary_path = os.path.join(this_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary → {summary_path}")
    print("=" * 70)
    print("Done. Next steps:")
    print("  1. Restart KI training — full_training_dataset.py will auto-load fast_q01/q99")
    print("     from each embodiment's norm_stats_delta/ directory.")
    print("  2. Verify: python -c \"from src.data.full_training_dataset import KISubtaskDataset; "
          "print('ok')\"")
    print("=" * 70)


if __name__ == "__main__":
    main()
