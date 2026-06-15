#!/usr/bin/env python3
"""
Per-Embodiment Cholesky / Σ Comparison (DELTA convention — matches KI training)
================================================================================
Computes one Σ + Cholesky per dataset (Robotwin, Cobot_magic, Split_aloha) on
KI-training-aligned **delta** actions:

    For each chunk of length C starting at frame t:
        state(t)        = action(t)                       # raw [14]
        chunk_abs[i]    = action(t+1+i)                   # i = 0..C-1
        target[i, d]    = chunk_abs[i, d] - state(t, d)   if d is an arm dim
                        = chunk_abs[i, d]                  if d is a gripper dim
                          (delta_mask = [True]*6 + [False] + [True]*6 + [False])

Then z-score normalize per (t, d):
        delta_mu[t, d]    = mean(target[:, t, d])
        delta_sigma[t, d] = std (target[:, t, d])  (clamped ≥ 1e-6)
        z[i, t, d] = (target[:, t, d] - delta_mu) / delta_sigma

Σ is computed on the z-scored target. Shrinkage Σ_reg = β·Σ + (1−β)·I, then
Cholesky.

Outputs written to tools/correlation_analysis/<dataset>/ AND
<dataset_root>/norm_stats_delta/ (where the KI dataset auto-discovers them):
    Sigma.npy, Sigma_reg.npy, cholesky.npy
    delta_mu.npy        [C, 14]
    delta_sigma.npy     [C, 14]
    meta.json

Run:
    python tools/correlation_analysis/compute_per_embodiment_cholesky.py
    python tools/correlation_analysis/compute_per_embodiment_cholesky.py \
        --max_files 5 --stride 30   # dry-run
"""

import argparse
import glob
import json
import os
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

DATASET_ROOT = "/mnt/3466ADC766AD8A66/1. QWEN_pretraining/Pretraining_dataset/Dataset_Subtask"
# On-disk dataset directory names. Matched case-insensitively by the helper.
DATASETS = ["RoboTwin", "Cobot_magic_dataset", "Split_aloha_dataset"]
ACTION_DIM = 14
# Default delta_mask for the 14-DoF dual-arm layout: 6 left arm | 1 left gripper |
#   6 right arm | 1 right gripper. True = train as delta-from-state, False = absolute.
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
GRIPPER_DIMS = tuple(int(i) for i in np.where(~DELTA_MASK)[0])
SHRINK_BETA = 0.5  # matches src/action_expert.py:216

# Canonical gripper convention: 0 = CLOSED, 1 = OPEN. Cobot and Split_aloha ship
# with the opposite raw sign (1=closed/0=open) and Split_aloha's action column
# is 26-dim — we instead source 14-dim trajectories from observation.state.
# All this is encapsulated in src.data._gripper_convention.
import sys as _sys
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from src.data._gripper_convention import (  # noqa: E402
    action_column_name,
    canonicalise,
)


# ---------------------------------------------------------------------------
# Delta target builder (matches KI training convention)
# ---------------------------------------------------------------------------

def build_delta_target(actions: np.ndarray, start_t: int, chunk_size: int) -> np.ndarray:
    """Build one [chunk_size, 14] target row using the delta convention.

        state(t)        = actions[start_t]                # raw [14]
        chunk_abs[i]    = actions[start_t + 1 + i]
        target[i, d]    = chunk_abs[i, d] - state(t, d)   if delta_mask[d]
                        = chunk_abs[i, d]                  otherwise

    Assumes start_t + chunk_size + 1 <= len(actions); caller checks.
    """
    state = actions[start_t].astype(np.float32, copy=False)
    chunk_abs = actions[start_t + 1: start_t + 1 + chunk_size].astype(np.float32, copy=False)
    target = chunk_abs.copy()
    target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
    return target  # [C, 14]


# ---------------------------------------------------------------------------
# Chunk extraction
# ---------------------------------------------------------------------------

def discover_parquets(root: str) -> list:
    return sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))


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


def extract_chunks_for_dataset(
    root: str, name: str, chunk_size: int, stride: int,
    max_chunks: int, max_files: Optional[int],
):
    """Build raw delta+absolute targets per the KI-training delta convention.

    Returns:
        targets : [N, chunk_size, 14] — un-normalized; arm dims hold deltas
                  (action_t+1+i - state_t), gripper dims hold absolute action_t+1+i.
        meta    : dict with episode/frame counts.

    Stats (delta_mu / delta_sigma) are computed by the caller from `targets`.

    Per-dataset specifics (delegated to src.data._gripper_convention):
      - Action source column: `action` for RoboTwin/Cobot, `observation.state`
        for Split_aloha (whose `action` col is 26-dim, not the canonical 14).
      - Gripper sign: canonicalised to 0=CLOSED, 1=OPEN. Cobot and Split_aloha
        raw data uses the opposite convention (1=closed) and is flipped here.
    """
    folder = os.path.join(root, name)
    files = discover_parquets(folder)
    # Deterministic shuffle so the max_chunks cap samples uniformly across the
    # dataset rather than truncating to the first N lexicographic files.
    rng = np.random.default_rng(seed=0)
    rng.shuffle(files)
    if max_files:
        files = files[:max_files]
    if not files:
        raise RuntimeError(f"No parquet files under {folder}/data")

    action_col = action_column_name(name)

    all_targets = []
    n_episodes = 0
    n_total_frames = 0
    pbar = tqdm(files, desc=f"  {name} [src={action_col}]")
    for fp in pbar:
        try:
            df = pd.read_parquet(fp, columns=[action_col])
        except Exception:
            continue

        rows = df[action_col].values
        parsed = [safe_parse_action_row(r) for r in rows]
        # Canonicalise: enforces 14-dim AND flips gripper for Cobot/Split_aloha
        # so that 0 = CLOSED, 1 = OPEN downstream (matches RoboTwin natively).
        parsed = [canonicalise(r, name) for r in parsed]
        parsed = [r for r in parsed if r is not None]
        # Need at least chunk_size + 1 frames: state(t) + chunk_size future targets.
        if len(parsed) < chunk_size + 1:
            continue
        actions = np.stack(parsed)  # [T, 14] (canonical convention)

        n_episodes += 1
        n_total_frames += len(actions)

        n_steps = len(actions)
        for s in range(0, n_steps - chunk_size, stride):  # need s+chunk_size <= T-1
            target = build_delta_target(actions, s, chunk_size)  # [C, 14]
            all_targets.append(target)
            if len(all_targets) >= max_chunks:
                break
        if len(all_targets) >= max_chunks:
            break

    if not all_targets:
        raise RuntimeError(f"{name}: no usable chunks")
    arr = np.stack(all_targets).astype(np.float32)  # [N, chunk_size, 14]
    fps_estimate = 25
    hours_estimate = n_total_frames / fps_estimate / 3600
    return arr, {
        "n_chunks": int(arr.shape[0]),
        "n_episodes": int(n_episodes),
        "n_frames_total": int(n_total_frames),
        "hours_estimate_fps25": round(float(hours_estimate), 2),
        "files_used": len(files),
    }


# ---------------------------------------------------------------------------
# Σ + Cholesky
# ---------------------------------------------------------------------------

def compute_sigma_chol(targets: np.ndarray):
    """Z-score targets per (t, d), then compute Σ + Cholesky on z-scored space.

    Returns Sigma, Sigma_reg, L_shrunk, L_raw, delta_mu, delta_sigma, round-trip error.

    L_raw  = cholesky(Sigma + 1e-6·I)  — RAW, no beta shrinkage baked in.
             This is what action_correlation_cholesky.npy stores so that
             action_expert.load_stats(shrink_beta=0.5) applies shrinkage
             exactly once, matching behaviour-1k's convention.

    L_shrunk = cholesky(Sigma_reg)  where Sigma_reg = β·Σ + (1−β)·I.
               Kept for analysis files (cholesky.npy / Sigma_reg.npy) only.
               Do NOT feed this to load_stats — it would double-shrink.

    The KI dataset will read delta_mu/delta_sigma to z-score every chunk it
    emits; the model's compute_loss / generate_noise then operate in this
    z-scored space. At inference, action_expert.denormalize_actions(...) uses
    these same stats (loaded as action_mu / action_sigma) to invert.
    """
    N, H, D = targets.shape
    delta_mu = targets.mean(axis=0).astype(np.float32)                      # [H, D]
    delta_sigma = np.maximum(targets.std(axis=0), 1e-6).astype(np.float32)  # [H, D]

    # Fix gripper dims to μ=0.5, σ=0.5 so the model sees symmetric z-scores
    # (open→+1, closed→−1) regardless of dataset-specific open/close dominance.
    # Canonical gripper ∈ [0,1]: data-driven stats are biased by usage pattern
    # (e.g. Cobot μ≈0.02 after flip → "open" z≈+6.5, losing all close signal).
    delta_mu[:, list(GRIPPER_DIMS)] = 0.5
    delta_sigma[:, list(GRIPPER_DIMS)] = 0.5

    z = ((targets - delta_mu[None]) / delta_sigma[None]).astype(np.float32)  # [N,H,D]
    flat = z.reshape(N, H * D)
    Sigma = np.cov(flat, rowvar=False).astype(np.float32)                    # [H*D, H*D]

    # Raw Cholesky: epsilon-only regularisation for numerical stability.
    # load_stats(shrink_beta=0.5) will apply β·Σ+(1−β)·I exactly once.
    Sigma_raw = Sigma + 1e-6 * np.eye(H * D, dtype=np.float32)
    L_raw = np.linalg.cholesky(Sigma_raw).astype(np.float32)

    # Shrunk Cholesky: kept for analysis outputs only.
    Sigma_reg = SHRINK_BETA * Sigma + (1 - SHRINK_BETA) * np.eye(H * D, dtype=np.float32)
    L_shrunk = np.linalg.cholesky(Sigma_reg).astype(np.float32)

    err = np.linalg.norm(L_shrunk @ L_shrunk.T - Sigma_reg) / np.linalg.norm(Sigma_reg)
    return Sigma, Sigma_reg, L_shrunk, L_raw, delta_mu, delta_sigma, float(err)


# ---------------------------------------------------------------------------
# Pairwise similarity
# ---------------------------------------------------------------------------

def vec_pearson(a: np.ndarray, b: np.ndarray) -> float:
    av = a.flatten()
    bv = b.flatten()
    av = av - av.mean()
    bv = bv - bv.mean()
    return float(av.dot(bv) / (np.linalg.norm(av) * np.linalg.norm(bv) + 1e-12))


def frob_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))


def top_eig_overlap(a: np.ndarray, b: np.ndarray, k: int = 20):
    ea = np.sort(np.linalg.eigvalsh(a))[::-1][:k]
    eb = np.sort(np.linalg.eigvalsh(b))[::-1][:k]
    cos = float(ea.dot(eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12))
    return cos, ea, eb


def principal_angles(a: np.ndarray, b: np.ndarray, k: int = 20):
    """Mean of principal angles (degrees) between top-k eigenvector subspaces."""
    _, va = np.linalg.eigh(a)
    _, vb = np.linalg.eigh(b)
    Va = va[:, -k:]   # eigh returns ascending → take last k
    Vb = vb[:, -k:]
    M = Va.T @ Vb
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles = np.degrees(np.arccos(s))
    return float(np.mean(angles)), float(np.max(angles))


def block_means(Sigma: np.ndarray, H: int, D: int = ACTION_DIM):
    """Average |Σ| within each (dim_block_i, dim_block_j) block, summed over time.

    Blocks: 0=left arm (0-5), 1=left gripper (6), 2=right arm (7-12), 3=right gripper (13).
    Returns 4×4 matrix.
    """
    blocks = [list(range(0, 6)), [6], list(range(7, 13)), [13]]
    out = np.zeros((4, 4), dtype=np.float32)
    Sigma_4d = Sigma.reshape(H, D, H, D)
    for i, bi in enumerate(blocks):
        for j, bj in enumerate(blocks):
            sub = Sigma_4d[:, bi][:, :, :, bj]   # [H, |bi|, H, |bj|]
            out[i, j] = float(np.mean(np.abs(sub)))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DATASET_ROOT)
    ap.add_argument("--out_dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max_chunks", type=int, default=50000)
    ap.add_argument("--max_files", type=int, default=None,
                    help="cap parquet files per dataset (dry-run)")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    print(f"Computing per-embodiment Σ + Cholesky")
    print(f"  root        : {args.root}")
    print(f"  chunk_size  : {args.chunk_size}")
    print(f"  stride      : {args.stride}")
    print(f"  max_chunks  : {args.max_chunks}")
    print(f"  shrink β    : {SHRINK_BETA}")
    print()

    results = {}
    for name in args.datasets:
        out = os.path.join(args.out_dir, name)
        os.makedirs(out, exist_ok=True)

        chunks, meta = extract_chunks_for_dataset(
            args.root, name, args.chunk_size, args.stride,
            args.max_chunks, args.max_files,
        )
        print(f"  {name}: chunks={chunks.shape}, episodes={meta['n_episodes']}, "
              f"~hours={meta['hours_estimate_fps25']:.1f}")

        Sigma, Sigma_reg, L_shrunk, L_raw, delta_mu, delta_sigma, rt_err = compute_sigma_chol(chunks)
        # 1) Analysis output dir (used by the comparison report + per-emb stack).
        np.save(os.path.join(out, "Sigma.npy"), Sigma)
        np.save(os.path.join(out, "Sigma_reg.npy"), Sigma_reg)
        np.save(os.path.join(out, "cholesky.npy"), L_shrunk)   # shrunk — analysis only
        np.save(os.path.join(out, "delta_mu.npy"), delta_mu)
        np.save(os.path.join(out, "delta_sigma.npy"), delta_sigma)
        # 2) Mirror into <dataset_root>/norm_stats_delta/ so the KI dataset
        #    auto-discovers them at training time without extra CLI args.
        ds_stats_dir = os.path.join(args.root, name, "norm_stats_delta")
        os.makedirs(ds_stats_dir, exist_ok=True)
        np.save(os.path.join(ds_stats_dir, "delta_mu.npy"), delta_mu)
        np.save(os.path.join(ds_stats_dir, "delta_sigma.npy"), delta_sigma)
        # action_correlation_cholesky.npy stores the RAW Cholesky (no beta
        # shrinkage baked in) so action_expert.load_stats(shrink_beta=0.5)
        # applies shrinkage exactly once — matching behaviour-1k's convention.
        np.save(os.path.join(ds_stats_dir, "action_correlation_cholesky.npy"), L_raw)
        np.save(os.path.join(ds_stats_dir, "action_mu.npy"), delta_mu)
        np.save(os.path.join(ds_stats_dir, "action_sigma.npy"), delta_sigma)

        meta["roundtrip_rel_err"] = rt_err
        meta["sigma_diag_mean"] = float(np.mean(np.diag(Sigma)))
        meta["sigma_diag_max"] = float(np.max(np.diag(Sigma)))
        meta["top5_eigvals"] = [float(x) for x in
                                np.sort(np.linalg.eigvalsh(Sigma))[::-1][:5]]
        meta["convention"] = "delta (arm = action_t+1+i - state_t; gripper = absolute)"
        meta["delta_mask"] = DELTA_MASK.tolist()
        meta["norm_stats_delta_dir"] = ds_stats_dir
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"    Σ diag mean={meta['sigma_diag_mean']:.4f}, "
              f"top5 eigvals={meta['top5_eigvals']}, rt_err={rt_err:.2e}")
        results[name] = (Sigma, Sigma_reg, meta)
        print()

    # ---------------- Pairwise comparison ----------------
    if len(results) >= 2:
        print("=" * 78)
        print("PAIRWISE SIMILARITY")
        print("=" * 78)
        names = list(results.keys())
        H = args.chunk_size

        pearsons = []
        rows = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_name, b_name = names[i], names[j]
                Sa, _, _ = results[a_name]
                Sb, _, _ = results[b_name]

                pearson = vec_pearson(Sa, Sb)
                frob = frob_rel(Sa, Sb)
                eig_cos, ea, eb = top_eig_overlap(Sa, Sb, k=20)
                ang_mean, ang_max = principal_angles(Sa, Sb, k=20)
                Ba = block_means(Sa, H)
                Bb = block_means(Sb, H)
                block_pearson = vec_pearson(Ba, Bb)

                pearsons.append(pearson)
                rows.append({
                    "pair": f"{a_name} ↔ {b_name}",
                    "pearson_vec(Σ)": pearson,
                    "frob_rel": frob,
                    "top20_eig_cos": eig_cos,
                    "principal_angle_deg_mean": ang_mean,
                    "principal_angle_deg_max": ang_max,
                    "block_pattern_pearson": block_pearson,
                })

        # Print table
        for r in rows:
            print(f"\n  {r['pair']}")
            print(f"    Pearson(vec Σ)         : {r['pearson_vec(Σ)']:+.4f}")
            print(f"    Frob ‖Σa-Σb‖/‖Σa‖      : {r['frob_rel']:.4f}")
            print(f"    Top-20 eigval cos      : {r['top20_eig_cos']:+.4f}")
            print(f"    Top-20 eigvec ∠ (mean) : {r['principal_angle_deg_mean']:.2f}°")
            print(f"    Top-20 eigvec ∠ (max)  : {r['principal_angle_deg_max']:.2f}°")
            print(f"    Block-pattern Pearson  : {r['block_pattern_pearson']:+.4f}")

        # Save report
        report_path = os.path.join(args.out_dir, "pairwise_report.json")
        with open(report_path, "w") as f:
            json.dump({"pairs": rows, "datasets": list(results.keys())},
                      f, indent=2)
        print(f"\n  → wrote {report_path}")

        # ---------------- Decision ----------------
        avg_pearson = float(np.mean(pearsons))
        print()
        print("=" * 78)
        print(f"AVG Pearson(vec Σ) over pairs = {avg_pearson:.4f}")
        if avg_pearson > 0.85:
            decision = "POOL — single Cholesky from concatenated normalized data"
        elif avg_pearson > 0.60:
            decision = "POOL+SHRINK — pooled Σ with stronger shrinkage (β≈0.3)"
        else:
            decision = "PER-EMB — per-embodiment routing is justified"
        print(f"RECOMMENDATION: {decision}")
        print("=" * 78)

    # Optional plots
    if not args.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            n = len(results)
            fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
            if n == 1:
                axes = [axes]
            for ax, (name, (S, _, _)) in zip(axes, results.items()):
                im = ax.imshow(S, cmap="RdBu_r",
                               vmin=-np.abs(S).max(), vmax=np.abs(S).max())
                ax.set_title(name, fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                plt.colorbar(im, ax=ax, fraction=0.046)
            fig.suptitle("Σ heatmaps (per embodiment)")
            fig.tight_layout()
            heatmap_path = os.path.join(args.out_dir, "sigma_heatmaps.png")
            fig.savefig(heatmap_path, dpi=120)
            plt.close(fig)
            print(f"  → wrote {heatmap_path}")

            # eigenvalue spectra
            fig, ax = plt.subplots(figsize=(6, 4))
            for name, (S, _, _) in results.items():
                ev = np.sort(np.linalg.eigvalsh(S))[::-1][:50]
                ax.semilogy(ev, label=name, lw=1.5)
            ax.set_xlabel("rank"); ax.set_ylabel("eigenvalue")
            ax.set_title("Top-50 eigenvalues of Σ")
            ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
            spec_path = os.path.join(args.out_dir, "eig_spectra.png")
            fig.tight_layout(); fig.savefig(spec_path, dpi=120); plt.close(fig)
            print(f"  → wrote {spec_path}")
        except Exception as e:
            print(f"  (plot skipped: {e})")


if __name__ == "__main__":
    main()
