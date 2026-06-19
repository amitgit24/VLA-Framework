#!/usr/bin/env python3
"""
Per-Embodiment Cholesky / delta-stats CREATION (DELTA convention — matches KI training)
=======================================================================================
Creates, for each embodiment dataset, the per-timestep delta-action normalization
stats and the correlated-noise Cholesky factor the action expert / KI training read:

    <DATASET_ROOT>/<name>/norm_stats_delta/
        delta_mu.npy                     (chunk_size, 14)
        delta_sigma.npy                  (chunk_size, 14)
        action_mu.npy                    (chunk_size, 14)   # == delta_mu (inference denorm)
        action_sigma.npy                 (chunk_size, 14)   # == delta_sigma
        action_correlation_cholesky.npy  (chunk_size*14, chunk_size*14)   # RAW L = chol(Σ_z + 1e-6·I)

Delta convention (per chunk starting at frame t), using the ACTION column:
    state(t)     = action(t)
    chunk_abs[i] = action(t + 1 + i)             i = 0..chunk_size-1
    target[i, d] = chunk_abs[i, d] - state(t, d) if arm dim (delta_mask=True)
                 = chunk_abs[i, d]               if gripper dim (absolute)

Per-(t, d) stats over all sampled chunks, with gripper dims pinned to μ=0.5, σ=0.5.
Σ is computed on the z-scored, flattened targets; the RAW Cholesky is saved (no β
shrinkage baked in — action_expert.load_stats(shrink_beta=…) applies it once).

This file is CREATION-ONLY. The previous analysis outputs (Σ/Σ_reg dumps, pairwise
embodiment comparison report, eigen/heatmap plots) and the FAST tokenizer have been
removed — they are not needed for training.

Run:
    python compute_per_embodiment_cholesky.py --root <DATASET_ROOT> --datasets Robotwin Cobot_magic_dataset
    python compute_per_embodiment_cholesky.py --root <DATASET_ROOT> --datasets Robotwin --max_chunks -1   # all chunks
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

ACTION_DIM = 14
# 14-DoF dual-arm: 6 arm | 1 gripper | 6 arm | 1 gripper.  True = delta-from-state (arm).
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
GRIPPER_DIMS = tuple(int(i) for i in np.where(~DELTA_MASK)[0])
SEED = 0

# Gripper-convention helpers (action column name + 0=CLOSED/1=OPEN canonicalisation).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # BFL_policy_01/
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data._gripper_convention import action_column_name, canonicalise  # noqa: E402


def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int) -> np.ndarray:
    state = actions[start_t].astype(np.float32, copy=False)
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size].astype(np.float32, copy=False)
    target = chunk_abs.copy()
    target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
    return target  # (chunk_size, 14)


def discover_parquets(folder: str) -> list:
    return sorted(glob.glob(os.path.join(folder, "data", "**", "*.parquet"), recursive=True))


def safe_parse_action_row(v):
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


def extract_chunks(root: str, name: str, chunk_size: int, stride: int, max_chunks: Optional[int]):
    """Stack delta targets for one embodiment → (N, chunk_size, 14), plus a small meta."""
    folder = os.path.join(root, name)
    files = discover_parquets(folder)
    if not files:
        raise RuntimeError(f"No parquet files under {folder}/data")
    # Deterministic shuffle so a max_chunks cap samples uniformly across the dataset.
    np.random.default_rng(SEED).shuffle(files)

    action_col = action_column_name(name)
    all_targets, n_episodes, n_frames = [], 0, 0
    for fp in tqdm(files, desc=f"  {name} [src={action_col}]"):
        try:
            df = pd.read_parquet(fp, columns=[action_col])
        except Exception:
            continue
        parsed = [canonicalise(safe_parse_action_row(r), name) for r in df[action_col].values]
        parsed = [r for r in parsed if r is not None]
        if len(parsed) < chunk_size + 1:
            continue
        actions = np.stack(parsed)
        n_episodes += 1
        n_frames += len(actions)
        for s in range(0, len(actions) - chunk_size, stride):
            all_targets.append(build_delta_target(actions, s, chunk_size))
            if max_chunks is not None and len(all_targets) >= max_chunks:
                break
        if max_chunks is not None and len(all_targets) >= max_chunks:
            break

    if not all_targets:
        raise RuntimeError(f"{name}: no usable chunks (need T >= {chunk_size + 1})")
    arr = np.stack(all_targets).astype(np.float32)
    return arr, {"n_chunks": int(arr.shape[0]), "n_episodes": n_episodes, "n_frames": n_frames}


def compute_sigma_chol(targets: np.ndarray):
    """Z-score per (t,d) (gripper pinned), Σ via np.cov, RAW Cholesky."""
    N, H, D = targets.shape
    delta_mu = targets.mean(axis=0).astype(np.float32)
    delta_sigma = np.maximum(targets.std(axis=0), 1e-6).astype(np.float32)
    delta_mu[:, list(GRIPPER_DIMS)] = 0.5
    delta_sigma[:, list(GRIPPER_DIMS)] = 0.5

    z = ((targets - delta_mu[None]) / delta_sigma[None]).astype(np.float32)
    Sigma = np.cov(z.reshape(N, H * D), rowvar=False).astype(np.float32)
    L_raw = np.linalg.cholesky(Sigma + 1e-6 * np.eye(H * D, dtype=np.float32)).astype(np.float32)
    return delta_mu, delta_sigma, L_raw


def main():
    ap = argparse.ArgumentParser(description="Create per-embodiment delta stats + correlation Cholesky")
    ap.add_argument("--root", required=True,
                    help="Dataset root containing one sub-folder per embodiment (each with data/).")
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="Embodiment sub-folder names, e.g. Robotwin Cobot_magic_dataset Split_aloha_dataset")
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_chunks", type=int, default=50000,
                    help="Cap on chunks per embodiment (-1 = use ALL chunks).")
    args = ap.parse_args()
    max_chunks = None if args.max_chunks is not None and args.max_chunks < 0 else args.max_chunks

    print(f"Per-embodiment Cholesky/delta-stats creation  (chunk_size={args.chunk_size}, "
          f"stride={args.stride}, max_chunks={'ALL' if max_chunks is None else max_chunks})")
    for name in args.datasets:
        targets, meta = extract_chunks(args.root, name, args.chunk_size, args.stride, max_chunks)
        delta_mu, delta_sigma, L_raw = compute_sigma_chol(targets)

        out_dir = os.path.join(args.root, name, "norm_stats_delta")
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "delta_mu.npy"), delta_mu)
        np.save(os.path.join(out_dir, "delta_sigma.npy"), delta_sigma)
        np.save(os.path.join(out_dir, "action_mu.npy"), delta_mu)
        np.save(os.path.join(out_dir, "action_sigma.npy"), delta_sigma)
        np.save(os.path.join(out_dir, "action_correlation_cholesky.npy"), L_raw)
        meta.update({"chunk_size": args.chunk_size, "stride": args.stride,
                     "delta_mask": DELTA_MASK.tolist(),
                     "convention": "arm = action_t+1+i - state_t; gripper = absolute; gripper μ=σ=0.5"})
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"  {name}: chunks={meta['n_chunks']} eps={meta['n_episodes']} | "
              f"L={L_raw.shape} delta_mu={delta_mu.shape} → {out_dir}")


if __name__ == "__main__":
    main()
