#!/usr/bin/env python3
"""
Full-Coverage Random-Chunk Cholesky Generator (Analysis Only)
=============================================================
Recomputes delta_mu / delta_sigma / action_correlation_cholesky for ONE
embodiment (Robotwin by default) using:

  - ALL episodes under <root>/<name>/data/ (no max_files cap)
  - N random chunk start indices per episode (default 5), seed-controlled
  - Same delta convention, gripper override, and 1e-6·I regularisation as
    the legacy `compute_per_embodiment_cholesky.py`.

Writes to an ISOLATED output directory by default
(`<root>/<name>/norm_stats_delta_full24500_analysis/`) so the in-use
`norm_stats_delta/` files are NEVER overwritten.

Run (smoke, single chunk subdir):
    python tools/correlation_analysis/compute_full_random_cholesky.py \
        --name Robotwin --chunk_subdir chunk_00 --chunks_per_episode 5

Run (full sweep):
    python tools/correlation_analysis/compute_full_random_cholesky.py \
        --name Robotwin --chunks_per_episode 5
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# Repo root for src.* imports
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data._gripper_convention import action_column_name, canonicalise  # noqa: E402

ACTION_DIM = 14
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
GRIPPER_DIMS = tuple(int(i) for i in np.where(~DELTA_MASK)[0])


# ---------------------------------------------------------------------------
# Helpers (mirror legacy generator exactly)
# ---------------------------------------------------------------------------

def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int) -> np.ndarray:
    """[chunk_size, 14] target row. Arm dims = delta from state_t; grippers absolute."""
    state = actions[start_t].astype(np.float32, copy=False)
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size].astype(np.float32, copy=False)
    target = chunk_abs.copy()
    target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
    return target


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


def discover_parquets(root: str, chunk_subdir: Optional[str]) -> list:
    if chunk_subdir:
        pattern = os.path.join(root, "data", chunk_subdir, "*.parquet")
    else:
        pattern = os.path.join(root, "data", "**", "*.parquet")
    return sorted(glob.glob(pattern, recursive=True))


# ---------------------------------------------------------------------------
# Chunk extraction (random start indices per episode)
# ---------------------------------------------------------------------------

def extract_chunks_random(
    root: str,
    name: str,
    chunk_size: int,
    chunks_per_episode: int,
    seed: int,
    chunk_subdir: Optional[str] = None,
):
    """Random-start-index chunk sampler over ALL episodes.

    For each parquet file:
      - Read the action column (or observation.state for Split_aloha)
      - Canonicalise rows (no-op for Robotwin, gripper-flip for Cobot/Split_aloha)
      - Choose up to `chunks_per_episode` random start indices in [0, T - chunk_size)
        with the supplied seed (file-deterministic via base path hash + global seed)
      - Build delta targets

    Returns:
        targets: [N, chunk_size, 14] float32
        meta:    dict with n_episodes_used, n_chunks, n_files_total, n_files_used, etc.
    """
    folder = os.path.join(root, name)
    files = discover_parquets(folder, chunk_subdir)
    if not files:
        raise RuntimeError(f"No parquet files under {folder}/data"
                           f"{('/' + chunk_subdir) if chunk_subdir else ''}")
    n_files_total = len(files)

    action_col = action_column_name(name)
    base_rng = np.random.default_rng(seed)

    all_targets = []
    n_episodes_used = 0
    n_total_frames = 0
    n_files_skipped_short = 0
    n_files_skipped_err = 0

    pbar = tqdm(files, desc=f"  {name} [src={action_col}, seed={seed}]")
    for fp in pbar:
        try:
            df = pd.read_parquet(fp, columns=[action_col])
        except Exception:
            n_files_skipped_err += 1
            continue

        rows = df[action_col].values
        parsed = [safe_parse_action_row(r) for r in rows]
        parsed = [canonicalise(r, name) for r in parsed]
        parsed = [r for r in parsed if r is not None]
        if len(parsed) < chunk_size + 1:
            n_files_skipped_short += 1
            continue
        actions = np.stack(parsed)  # [T, 14]
        T = actions.shape[0]

        # Number of legal start indices: s in [0, T - chunk_size - 1] so that
        # s + chunk_size <= T - 1 (need state(t) + chunk_size future targets).
        max_start = T - chunk_size - 1
        if max_start < 0:
            n_files_skipped_short += 1
            continue

        # Per-file random starts. Use a file-specific seed so repeated runs
        # on the same dataset reproduce identical chunk selections without
        # global state coupling between files.
        file_seed = int(base_rng.integers(0, 2**31 - 1))
        file_rng = np.random.default_rng(file_seed)

        n_starts = min(chunks_per_episode, max_start + 1)
        # Sample WITHOUT replacement if possible; if max_start+1 < chunks_per_episode
        # we just take all legal starts.
        if max_start + 1 <= chunks_per_episode:
            starts = np.arange(max_start + 1)
        else:
            starts = file_rng.choice(max_start + 1, size=n_starts, replace=False)

        for s in starts:
            target = build_delta_target(actions, int(s), chunk_size)
            all_targets.append(target)

        n_episodes_used += 1
        n_total_frames += T

    if not all_targets:
        raise RuntimeError(f"{name}: no usable chunks extracted")

    arr = np.stack(all_targets).astype(np.float32)
    fps_estimate = 25
    hours_estimate = n_total_frames / fps_estimate / 3600
    meta = {
        "n_chunks": int(arr.shape[0]),
        "n_episodes_used": int(n_episodes_used),
        "n_files_total": int(n_files_total),
        "n_files_skipped_short": int(n_files_skipped_short),
        "n_files_skipped_err": int(n_files_skipped_err),
        "n_frames_total": int(n_total_frames),
        "hours_estimate_fps25": round(float(hours_estimate), 2),
        "chunks_per_episode_target": int(chunks_per_episode),
        "seed": int(seed),
    }
    return arr, meta


# ---------------------------------------------------------------------------
# Σ + Cholesky (identical to legacy, kept inline for self-containment)
# ---------------------------------------------------------------------------

def compute_sigma_chol(targets: np.ndarray):
    N, H, D = targets.shape
    delta_mu = targets.mean(axis=0).astype(np.float32)
    delta_sigma = np.maximum(targets.std(axis=0), 1e-6).astype(np.float32)

    # Hard override for gripper dims (matches legacy line 224-225)
    delta_mu[:, list(GRIPPER_DIMS)] = 0.5
    delta_sigma[:, list(GRIPPER_DIMS)] = 0.5

    z = ((targets - delta_mu[None]) / delta_sigma[None]).astype(np.float32)
    flat = z.reshape(N, H * D)
    Sigma = np.cov(flat, rowvar=False).astype(np.float32)

    # RAW Cholesky: 1e-6·I regularisation only (no β shrinkage baked in).
    Sigma_raw = Sigma + 1e-6 * np.eye(H * D, dtype=np.float32)
    L_raw = np.linalg.cholesky(Sigma_raw).astype(np.float32)

    rt_err = float(
        np.linalg.norm(L_raw @ L_raw.T - Sigma_raw)
        / (np.linalg.norm(Sigma_raw) + 1e-12)
    )
    return Sigma, L_raw, delta_mu, delta_sigma, rt_err


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/mnt/3466ADC766AD8A66/Accenture QWEN action expert KI training/"
                "QWEN_Pretraining_Final_behaviour_action_expert_v3_v4/Dataset",
        help="Dataset root containing <name>/data/chunk_*/episode_*.parquet",
    )
    ap.add_argument("--name", default="Robotwin")
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--chunks_per_episode", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--chunk_subdir",
        default=None,
        help="Optional: limit to one chunk subdir (e.g. chunk_00) for smoke testing",
    )
    ap.add_argument(
        "--out_subdir_name",
        default="norm_stats_delta_full24500_analysis",
        help="Output subdir name inside <root>/<name>/ (will be created)",
    )
    args = ap.parse_args()

    print("=" * 78)
    print("Full-Coverage Random-Chunk Cholesky Generator (Analysis Only)")
    print("=" * 78)
    print(f"  dataset root        : {args.root}")
    print(f"  embodiment          : {args.name}")
    print(f"  chunk_size          : {args.chunk_size}")
    print(f"  chunks_per_episode  : {args.chunks_per_episode}")
    print(f"  seed                : {args.seed}")
    print(f"  chunk_subdir filter : {args.chunk_subdir or '(all chunks)'}")
    print(f"  output subdir       : {args.out_subdir_name}")
    print()

    t0 = time.time()
    targets, meta = extract_chunks_random(
        root=args.root,
        name=args.name,
        chunk_size=args.chunk_size,
        chunks_per_episode=args.chunks_per_episode,
        seed=args.seed,
        chunk_subdir=args.chunk_subdir,
    )
    t_extract = time.time() - t0
    print(f"\n  Extracted {targets.shape[0]:,} chunks "
          f"from {meta['n_episodes_used']:,} episodes "
          f"({meta['n_files_total']:,} files total, "
          f"{meta['n_files_skipped_short']} short-skipped, "
          f"{meta['n_files_skipped_err']} error-skipped) "
          f"in {t_extract:.1f}s")
    print(f"  targets shape: {targets.shape}, dtype={targets.dtype}")
    print(f"  est. hours @ 25fps: {meta['hours_estimate_fps25']}")

    t1 = time.time()
    Sigma, L_raw, delta_mu, delta_sigma, rt_err = compute_sigma_chol(targets)
    t_stats = time.time() - t1
    print(f"\n  Σ + Cholesky computed in {t_stats:.1f}s")
    print(f"  Σ shape: {Sigma.shape},  L shape: {L_raw.shape}")
    print(f"  delta_mu shape: {delta_mu.shape},  delta_sigma shape: {delta_sigma.shape}")
    print(f"  L @ L.T roundtrip rel err: {rt_err:.3e}")

    # Sanity checks
    assert delta_mu.shape == (args.chunk_size, ACTION_DIM)
    assert delta_sigma.shape == (args.chunk_size, ACTION_DIM)
    assert L_raw.shape == (args.chunk_size * ACTION_DIM, args.chunk_size * ACTION_DIM)
    for d in GRIPPER_DIMS:
        assert np.all(delta_mu[:, d] == 0.5), f"gripper dim {d} mu override failed"
        assert np.all(delta_sigma[:, d] == 0.5), f"gripper dim {d} sigma override failed"

    # Write to ISOLATED output dir
    out_dir = os.path.join(args.root, args.name, args.out_subdir_name)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "delta_mu.npy"), delta_mu)
    np.save(os.path.join(out_dir, "delta_sigma.npy"), delta_sigma)
    np.save(os.path.join(out_dir, "action_correlation_cholesky.npy"), L_raw)
    np.save(os.path.join(out_dir, "Sigma.npy"), Sigma)

    # Eigenvalue diagnostics
    eigs = np.sort(np.linalg.eigvalsh(Sigma))[::-1]
    top5 = [float(x) for x in eigs[:5]]
    bot5 = [float(x) for x in eigs[-5:]]
    cond = float(eigs[0] / max(eigs[-1], 1e-30))

    meta_out = {
        **meta,
        "extract_seconds": round(t_extract, 1),
        "stats_seconds": round(t_stats, 1),
        "chunk_size": args.chunk_size,
        "action_dim": ACTION_DIM,
        "roundtrip_rel_err": rt_err,
        "sigma_diag_mean": float(np.mean(np.diag(Sigma))),
        "sigma_diag_max": float(np.max(np.diag(Sigma))),
        "sigma_top5_eigvals": top5,
        "sigma_bot5_eigvals": bot5,
        "sigma_condition_number": cond,
        "delta_mask": DELTA_MASK.tolist(),
        "gripper_dims_overridden": list(GRIPPER_DIMS),
        "convention": "delta (arm = action_t+1+i - state_t; gripper = absolute)",
        "gripper_override": "mu=0.5, sigma=0.5 (hard, matches legacy)",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    print(f"\n  → Wrote outputs to {out_dir}")
    print(f"    delta_mu.npy                     [{delta_mu.shape}]")
    print(f"    delta_sigma.npy                  [{delta_sigma.shape}]")
    print(f"    action_correlation_cholesky.npy  [{L_raw.shape}]")
    print(f"    Sigma.npy                        [{Sigma.shape}]")
    print(f"    meta.json")
    print(f"\n  Σ diagnostics:")
    print(f"    diag mean         : {meta_out['sigma_diag_mean']:.4f}")
    print(f"    top5 eigvals      : {top5}")
    print(f"    bot5 eigvals      : {bot5}")
    print(f"    condition number  : {cond:.3e}")
    print("=" * 78)


if __name__ == "__main__":
    main()
