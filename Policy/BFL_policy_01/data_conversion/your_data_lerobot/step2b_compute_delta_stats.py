"""Step 2b — Delta-action stats + correlation Cholesky → norm_stats_delta/.

Faithful port of the canonical generator
  archive/debug_and_testing/diagnostics/correlation_analysis/compute_per_embodiment_cholesky.py
so the stats match the methodology the shipped model was trained with.

Delta convention (per chunk, start frame t), using the ACTION column only:
    state(t)     = action[t]                                   # raw [D]
    chunk_abs[i] = action[t+1+i]                  i = 0..C-1
    target[i, d] = chunk_abs[i, d] - state(t, d)  if arm dim (DELTA_MASK[d])
                 = chunk_abs[i, d]                 if gripper dim (absolute)

Per-(t, d) stats over all chunks, with gripper dims pinned to μ=0.5, σ=0.5 so the
model sees symmetric gripper z-scores (open→+1, closed→−1):
    delta_mu[t, d], delta_sigma[t, d]  (σ clamped ≥ 1e-6)

Σ is computed on the z-scored, flattened targets; the RAW Cholesky (ε-regularised
only — NO β shrinkage, applied later by action_expert.load_stats) is saved.

Writes into <TRAINING_DATA_ROOT>/<repo_id>/norm_stats_delta/:
    delta_mu.npy                     (C, D)
    delta_sigma.npy                  (C, D)
    action_mu.npy                    (C, D)   # == delta_mu (inference denorm)
    action_sigma.npy                 (C, D)   # == delta_sigma
    action_correlation_cholesky.npy  (C*D, C*D)   # L_raw = chol(Σ + 1e-6·I)

NOTE: fast_q01.npy / fast_q99.npy are produced separately by the FAST tokenizer
tool (tools/ki_fast_tokenizer/), not here.

Run AFTER step3 (over the merged dataset).

Usage:
  python step2b_compute_delta_stats.py
  python step2b_compute_delta_stats.py --repo-id some_repo --chunk-size 30 --stride 5
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import CHUNK_SIZE, DELTA_MASK, MERGED_REPO_ID, TRAINING_DATA_ROOT

# Match the canonical generator's sampling defaults.
DEFAULT_STRIDE = 5
DEFAULT_MAX_CHUNKS = None   # None = use ALL chunks (no cap)
SEED = 0


def _episode_actions(pf: Path) -> np.ndarray:
    df = pd.read_parquet(pf, columns=["action"])
    return np.vstack(df["action"].values).astype(np.float32)   # (T, D)


def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int,
                       arm_mask: np.ndarray) -> np.ndarray:
    state = actions[start_t]
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size]
    target = chunk_abs.copy()
    target[:, arm_mask] = chunk_abs[:, arm_mask] - state[None, arm_mask]
    return target   # (chunk_size, D)


def collect_targets(repo_id: str, chunk_size: int, stride: int, max_chunks):
    """Stack every delta target into one array (canonical approach).

    Returns (N, chunk_size, D).  max_chunks=None → all chunks.  At full scale
    (~2.3M chunks × 420 ≈ 4 GB) this is held in RAM, then np.cov runs on it.
    """
    chunk_dir = TRAINING_DATA_ROOT / repo_id / "data" / "chunk-000"
    parquet_files = sorted(chunk_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {chunk_dir}")

    files = list(parquet_files)
    if max_chunks is not None:   # deterministic shuffle only matters when capping
        np.random.default_rng(SEED).shuffle(files)

    arm_mask = np.asarray(DELTA_MASK, dtype=bool)
    targets: list[np.ndarray] = []
    for pf in files:
        actions = _episode_actions(pf)
        if arm_mask.shape[0] != actions.shape[1]:
            raise ValueError(f"DELTA_MASK length {arm_mask.shape[0]} != action dim {actions.shape[1]}")
        if actions.shape[0] < chunk_size + 1:
            continue
        for s in range(0, actions.shape[0] - chunk_size, stride):   # s + chunk_size <= T-1
            targets.append(build_delta_target(actions, s, chunk_size, arm_mask))
            if max_chunks is not None and len(targets) >= max_chunks:
                break
        if max_chunks is not None and len(targets) >= max_chunks:
            break

    if len(targets) < 2:
        raise RuntimeError(f"Too few chunks (N={len(targets)}) in {repo_id}.")
    return np.stack(targets).astype(np.float32)   # (N, chunk_size, D)


def compute_stats(targets: np.ndarray):
    """Canonical: z-score per (t,d) (gripper pinned), then Σ via np.cov, then Cholesky."""
    N, H, D = targets.shape
    gripper_dims = list(np.where(~np.asarray(DELTA_MASK, dtype=bool))[0])

    delta_mu = targets.mean(axis=0).astype(np.float32)                      # (H, D)
    delta_sigma = np.maximum(targets.std(axis=0), 1e-6).astype(np.float32)  # (H, D)
    # Pin gripper dims to symmetric stats (open→+1, closed→−1).
    delta_mu[:, gripper_dims] = 0.5
    delta_sigma[:, gripper_dims] = 0.5

    z = ((targets - delta_mu[None]) / delta_sigma[None]).astype(np.float32)
    flat = z.reshape(N, H * D)
    Sigma = np.cov(flat, rowvar=False).astype(np.float32)                   # (H*D, H*D)
    # RAW Cholesky: ε-only regularisation; β shrinkage is applied later in load_stats.
    L_raw = np.linalg.cholesky(Sigma + 1e-6 * np.eye(H * D, dtype=np.float32)).astype(np.float32)
    return delta_mu, delta_sigma, L_raw, Sigma, N


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2b: delta stats + correlation Cholesky")
    parser.add_argument("--repo-id", default=MERGED_REPO_ID)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS,
                        help="Cap on chunks (default: None = use ALL chunks)")
    args = parser.parse_args()

    cap = "ALL" if args.max_chunks is None else args.max_chunks
    print(f"Computing delta + Cholesky stats for {args.repo_id}  "
          f"(chunk_size={args.chunk_size}, stride={args.stride}, max_chunks={cap}) …")
    targets = collect_targets(args.repo_id, args.chunk_size, args.stride, args.max_chunks)
    delta_mu, delta_sigma, L_raw, Sigma, N = compute_stats(targets)

    out_dir = TRAINING_DATA_ROOT / args.repo_id / "norm_stats_delta"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "delta_mu.npy", delta_mu)
    np.save(out_dir / "delta_sigma.npy", delta_sigma)
    np.save(out_dir / "action_mu.npy", delta_mu)        # inference denorm uses the same stats
    np.save(out_dir / "action_sigma.npy", delta_sigma)
    np.save(out_dir / "action_correlation_cholesky.npy", L_raw)

    rt = np.linalg.norm(L_raw @ L_raw.T - (Sigma + 1e-6 * np.eye(Sigma.shape[0], dtype=np.float32)))
    rt /= np.linalg.norm(Sigma + 1e-6 * np.eye(Sigma.shape[0], dtype=np.float32))
    print(f"  chunks used        : {N}")
    print(f"  delta_mu/sigma     : {delta_mu.shape}")
    print(f"  cholesky (L_raw)   : {L_raw.shape}   Σ diag mean={np.mean(np.diag(Sigma)):.4f}   rt_err={rt:.2e}")
    print(f"Saved → {out_dir}/ (delta_mu, delta_sigma, action_mu, action_sigma, action_correlation_cholesky)")
    print("  NOTE: fast_q01.npy / fast_q99.npy come from tools/ki_fast_tokenizer/ (separate).")


if __name__ == "__main__":
    main()
