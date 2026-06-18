#!/usr/bin/env python3
"""
Short-Run Cholesky / delta-stats generator  (episode-filtered subset)
======================================================================
Generates per-embodiment Cholesky + z-score stats for a SUBSET of episodes,
intended for the 20k-step sanity-training run on RoboTwin episodes 4500-4999.

Outputs go to a SEPARATE subdirectory (norm_stats_delta_shortrun/) so the
full-training stats in norm_stats_delta/ are NOT overwritten.

Also copies fast_q01.npy / fast_q99.npy from norm_stats_delta/ into the new
subdir so the FAST tokenizer path (which reads from the same subdir) continues
to work without retraining the tokenizer.

[FULL TRAINING] To regenerate full-training stats use:
    python tools/correlation_analysis/compute_per_embodiment_cholesky.py

Run (short run, RoboTwin 4500-4999):
    python tools/correlation_analysis/compute_shortrun_cholesky.py \
        --root /path/to/Dataset_Subtask \
        --start_episode 4500 --end_episode 4999

Dry-run:
    python tools/correlation_analysis/compute_shortrun_cholesky.py \
        --start_episode 4500 --end_episode 4999 --max_files 5 --stride 30
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

# [FULL TRAINING] Change DATASET_ROOT to the correct full-training path.
DATASET_ROOT = "/mnt/3466ADC766AD8A66/1. QWEN_pretraining/Pretraining_dataset/Dataset_Subtask"

# [SHORT RUN] Only RoboTwin is used in the short run (weight=1.0, others=0).
# [FULL TRAINING] Restore to ["RoboTwin", "Cobot_magic_dataset", "Split_aloha_dataset"]
#                 and use compute_per_embodiment_cholesky.py instead.
DATASETS = ["RoboTwin"]

# Output subdirectory name written under <dataset_root>/<name>/.
# [FULL TRAINING] The full-training loader uses "norm_stats_delta" (the default).
STATS_SUBDIR = "norm_stats_delta_shortrun"

ACTION_DIM = 14
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
GRIPPER_DIMS = tuple(int(i) for i in np.where(~DELTA_MASK)[0])
SHRINK_BETA = 0.5

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data._gripper_convention import action_column_name, canonicalise  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers (same logic as compute_per_embodiment_cholesky.py)
# ---------------------------------------------------------------------------

def _episode_idx_from_path(fp: str):
    """Extract episode index from filename like episode_4500.parquet → 4500."""
    try:
        return int(os.path.basename(fp).split("_")[1].split(".")[0])
    except Exception:
        return None


def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int) -> np.ndarray:
    state = actions[start_t].astype(np.float32, copy=False)
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size].astype(np.float32, copy=False)
    target = chunk_abs.copy()
    target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
    return target


def safe_parse_row(v):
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


def extract_chunks(
    root: str, name: str,
    chunk_size: int, stride: int,
    max_chunks: int, max_files: int | None,
    start_episode: int | None, end_episode: int | None,
):
    """Extract delta-convention chunks from a subset of episodes."""
    folder = os.path.join(root, name)
    all_files = sorted(
        glob.glob(os.path.join(folder, "data", "**", "*.parquet"), recursive=True)
    )

    # Episode filtering — matches full_training_dataset.py:336-342
    filtered = []
    skipped = 0
    for fp in all_files:
        idx = _episode_idx_from_path(fp)
        if idx is None:
            filtered.append(fp)  # unknown naming — include
            continue
        if start_episode is not None and idx < start_episode:
            skipped += 1
            continue
        if end_episode is not None and idx > end_episode:
            skipped += 1
            continue
        filtered.append(fp)

    print(f"  {name}: {len(filtered)} files in episode range "
          f"[{start_episode}, {end_episode}] ({skipped} filtered out)")

    if max_files:
        filtered = filtered[:max_files]
    if not filtered:
        raise RuntimeError(f"No parquet files after episode filtering for {name}")

    action_col = action_column_name(name)
    all_targets = []
    n_episodes, n_frames = 0, 0

    for fp in tqdm(filtered, desc=f"  {name} [src={action_col}]"):
        try:
            df = pd.read_parquet(fp, columns=[action_col])
        except Exception:
            continue
        rows = df[action_col].values
        parsed = [canonicalise(safe_parse_row(r), name) for r in rows]
        parsed = [r for r in parsed if r is not None]
        if len(parsed) < chunk_size + 1:
            continue
        actions = np.stack(parsed)
        n_episodes += 1
        n_frames += len(actions)
        for s in range(0, len(actions) - chunk_size, stride):
            all_targets.append(build_delta_target(actions, s, chunk_size))
            if len(all_targets) >= max_chunks:
                break
        if len(all_targets) >= max_chunks:
            break

    if not all_targets:
        raise RuntimeError(f"{name}: no usable chunks after filtering")

    arr = np.stack(all_targets).astype(np.float32)
    return arr, {
        "n_chunks": int(arr.shape[0]),
        "n_episodes": int(n_episodes),
        "n_frames_total": int(n_frames),
        "episode_range": [start_episode, end_episode],
        "files_used": len(filtered),
    }


def compute_sigma_chol(targets: np.ndarray):
    N, H, D = targets.shape
    delta_mu = targets.mean(axis=0).astype(np.float32)
    delta_sigma = np.maximum(targets.std(axis=0), 1e-6).astype(np.float32)

    # [GRIPPER OVERRIDE] Fix gripper dims to μ=0.5, σ=0.5 so the model sees
    # symmetric z-scores regardless of open/close dominance in the subset.
    # [FULL TRAINING] Same override applied in compute_per_embodiment_cholesky.py.
    delta_mu[:, list(GRIPPER_DIMS)] = 0.5
    delta_sigma[:, list(GRIPPER_DIMS)] = 0.5

    z = ((targets - delta_mu[None]) / delta_sigma[None]).astype(np.float32)
    flat = z.reshape(N, H * D)
    Sigma = np.cov(flat, rowvar=False).astype(np.float32)

    Sigma_raw = Sigma + 1e-6 * np.eye(H * D, dtype=np.float32)
    L_raw = np.linalg.cholesky(Sigma_raw).astype(np.float32)

    Sigma_reg = SHRINK_BETA * Sigma + (1 - SHRINK_BETA) * np.eye(H * D, dtype=np.float32)
    L_shrunk = np.linalg.cholesky(Sigma_reg).astype(np.float32)

    err = np.linalg.norm(L_shrunk @ L_shrunk.T - Sigma_reg) / np.linalg.norm(Sigma_reg)
    return Sigma, Sigma_reg, L_shrunk, L_raw, delta_mu, delta_sigma, float(err)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DATASET_ROOT)
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "shortrun"))
    ap.add_argument("--stats_subdir", default=STATS_SUBDIR,
                    help="Subdir written under <root>/<dataset>/ for stats files.")
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_chunks", type=int, default=50000)
    ap.add_argument("--max_files", type=int, default=None)
    # [SHORT RUN] Episode range for the 20k-step sanity run.
    # [FULL TRAINING] Remove --start_episode / --end_episode (use all episodes).
    ap.add_argument("--start_episode", type=int, default=4500,
                    help="First episode index to include (inclusive).")
    ap.add_argument("--end_episode", type=int, default=4999,
                    help="Last episode index to include (inclusive).")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    args = ap.parse_args()

    print("Computing short-run Cholesky / z-score stats")
    print(f"  root          : {args.root}")
    print(f"  episode range : [{args.start_episode}, {args.end_episode}]")
    print(f"  stats_subdir  : {args.stats_subdir}")
    print(f"  chunk_size    : {args.chunk_size}")
    print(f"  datasets      : {args.datasets}")
    print()

    for name in args.datasets:
        analysis_out = os.path.join(args.out_dir, name)
        os.makedirs(analysis_out, exist_ok=True)

        chunks, meta = extract_chunks(
            args.root, name,
            args.chunk_size, args.stride,
            args.max_chunks, args.max_files,
            args.start_episode, args.end_episode,
        )
        print(f"  {name}: {chunks.shape[0]} chunks, {meta['n_episodes']} episodes")

        Sigma, Sigma_reg, L_shrunk, L_raw, delta_mu, delta_sigma, rt_err = compute_sigma_chol(chunks)

        # Analysis dir (human inspection only)
        np.save(os.path.join(analysis_out, "Sigma.npy"), Sigma)
        np.save(os.path.join(analysis_out, "delta_mu.npy"), delta_mu)
        np.save(os.path.join(analysis_out, "delta_sigma.npy"), delta_sigma)

        # Stats dir — read by full_training_dataset.py at training time when norm_stats_subdir
        # is set to args.stats_subdir. Does NOT overwrite norm_stats_delta/.
        ds_stats_dir = os.path.join(args.root, name, args.stats_subdir)
        os.makedirs(ds_stats_dir, exist_ok=True)
        np.save(os.path.join(ds_stats_dir, "delta_mu.npy"), delta_mu)
        np.save(os.path.join(ds_stats_dir, "delta_sigma.npy"), delta_sigma)
        np.save(os.path.join(ds_stats_dir, "action_mu.npy"), delta_mu)
        np.save(os.path.join(ds_stats_dir, "action_sigma.npy"), delta_sigma)
        # Raw Cholesky (no beta baked in) — load_stats(shrink_beta=0.5) applies
        # shrinkage exactly once at runtime, matching behaviour-1k's convention.
        np.save(os.path.join(ds_stats_dir, "action_correlation_cholesky.npy"), L_raw)

        # Copy FAST quantile stats from norm_stats_delta/ so the FAST tokenizer
        # encode path works without retraining the tokenizer for the short run.
        # [FULL TRAINING] FAST stats live natively in norm_stats_delta/.
        full_stats_dir = os.path.join(args.root, name, "norm_stats_delta")
        for fname in ("fast_q01.npy", "fast_q99.npy"):
            src = os.path.join(full_stats_dir, fname)
            dst = os.path.join(ds_stats_dir, fname)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"    copied {fname} from norm_stats_delta/ → {args.stats_subdir}/")
            else:
                print(f"    WARNING: {src} not found — FAST encoding will fail. "
                      f"Run train_full_training_fast_tokenizer.py first.")

        meta["roundtrip_rel_err"] = rt_err
        meta["stats_subdir"] = ds_stats_dir
        meta["top5_eigvals"] = [float(x) for x in
                                np.sort(np.linalg.eigvalsh(Sigma))[::-1][:5]]
        meta["convention"] = "delta (arm = action_t+1+i - state_t; gripper = absolute; gripper mu/sigma fixed at 0.5/0.5)"
        with open(os.path.join(analysis_out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"    rt_err={rt_err:.2e}, top5 eigvals={meta['top5_eigvals']}")
        print(f"    stats written to: {ds_stats_dir}")
        print()

    print("Done. Run train_full_training_short_run.sh to start the 20k-step sanity run.")
    print("[FULL TRAINING] Use compute_per_embodiment_cholesky.py for all-data stats.")


if __name__ == "__main__":
    main()
