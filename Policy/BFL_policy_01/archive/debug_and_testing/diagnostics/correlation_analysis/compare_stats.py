#!/usr/bin/env python3
"""
Compare Legacy vs Full-Coverage Random-Chunk Stats (Analysis Only)
==================================================================
Reads two sets of (delta_mu, delta_sigma, action_correlation_cholesky) and
writes a markdown report quantifying drift in:
  - per-(t, d) μ
  - per-(t, d) σ (ratio analysis)
  - covariance Σ (reconstructed as L @ L.T)
  - Target-z impact: max |z| histograms under both stat sets on 1000 sampled
    real chunks (so we know whether the spike profile would change)
  - Dim-10 deep dive (the spike-driving dimension identified in diagnosis)

Writes:  tools/correlation_analysis/comparison_report_robotwin.md
"""

import argparse
import glob
import json
import os
import random
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# Repo imports for canonicalise()
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data._gripper_convention import action_column_name, canonicalise  # noqa: E402

ACTION_DIM = 14
DELTA_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False], dtype=bool)
GRIPPER_DIMS = tuple(int(i) for i in np.where(~DELTA_MASK)[0])


def load_stats(stats_dir: str) -> dict:
    mu = np.load(os.path.join(stats_dir, "delta_mu.npy")).astype(np.float64)
    sg = np.load(os.path.join(stats_dir, "delta_sigma.npy")).astype(np.float64)
    L = np.load(os.path.join(stats_dir, "action_correlation_cholesky.npy")).astype(np.float64)
    Sigma = L @ L.T
    return {
        "dir": stats_dir,
        "delta_mu": mu,
        "delta_sigma": sg,
        "L": L,
        "Sigma": Sigma,
    }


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


def sample_real_chunks(
    dataset_root: str,
    name: str,
    chunk_size: int,
    n_chunks: int,
    seed: int,
) -> np.ndarray:
    """Sample n_chunks delta-target chunks from random episodes for z-score impact tests."""
    rng = random.Random(seed)
    folder = os.path.join(dataset_root, name)
    files = sorted(glob.glob(os.path.join(folder, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise RuntimeError(f"No parquet under {folder}/data")
    rng.shuffle(files)

    col = action_column_name(name)
    out = []
    fi = 0
    while len(out) < n_chunks and fi < len(files):
        fp = files[fi]
        fi += 1
        try:
            df = pd.read_parquet(fp, columns=[col])
        except Exception:
            continue
        parsed = [safe_parse_action_row(r) for r in df[col].values]
        parsed = [canonicalise(r, name) for r in parsed]
        parsed = [r for r in parsed if r is not None]
        if len(parsed) < chunk_size + 1:
            continue
        actions = np.stack(parsed)
        T = actions.shape[0]
        max_start = T - chunk_size - 1
        if max_start < 0:
            continue
        s = rng.randint(0, max_start)
        state = actions[s].astype(np.float32)
        chunk_abs = actions[s + 1: s + 1 + chunk_size].astype(np.float32)
        target = chunk_abs.copy()
        target[:, DELTA_MASK] = chunk_abs[:, DELTA_MASK] - state[None, DELTA_MASK]
        out.append(target)
    return np.stack(out)  # [n_chunks, chunk_size, 14]


def fmt_grid_top_drift(diff: np.ndarray, k: int) -> List[Tuple[int, int, float]]:
    """Top-k (t, d) cells by |diff|. diff shape [T, D]. Returns list of (t, d, value)."""
    flat = np.abs(diff).flatten()
    idx = np.argsort(flat)[::-1][:k]
    out = []
    T, D = diff.shape
    for i in idx:
        t, d = int(i // D), int(i % D)
        out.append((t, d, float(diff[t, d])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        default="/mnt/3466ADC766AD8A66/Accenture QWEN action expert KI training/"
                "QWEN_Pretraining_Final_behaviour_action_expert_v3_v4/Dataset",
    )
    ap.add_argument("--name", default="Robotwin")
    ap.add_argument("--legacy_subdir", default="norm_stats_delta")
    ap.add_argument("--new_subdir", default="norm_stats_delta_full24500_analysis")
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--n_chunks_for_z", type=int, default=1000)
    ap.add_argument("--z_sample_seed", type=int, default=99)
    ap.add_argument(
        "--out_report",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "comparison_report_robotwin.md"),
    )
    args = ap.parse_args()

    legacy_dir = os.path.join(args.root, args.name, args.legacy_subdir)
    new_dir = os.path.join(args.root, args.name, args.new_subdir)

    print(f"  legacy: {legacy_dir}")
    print(f"  new   : {new_dir}")

    L = load_stats(legacy_dir)
    N = load_stats(new_dir)

    # ---- mu diff ----
    mu_diff = N["delta_mu"] - L["delta_mu"]
    mu_max_abs = float(np.max(np.abs(mu_diff)))
    mu_rms_per_dim = np.sqrt((mu_diff ** 2).mean(axis=0))  # [14]
    mu_top10 = fmt_grid_top_drift(mu_diff, k=10)

    # ---- sigma ratio ----
    sg_old = L["delta_sigma"]
    sg_new = N["delta_sigma"]
    # Ratio = new / old. Gripper dims will be 1.0 because both are forced to 0.5.
    sg_ratio = sg_new / np.maximum(sg_old, 1e-12)
    max_ratio = float(np.max(sg_ratio))
    min_ratio = float(np.min(sg_ratio))
    rms_ratio_per_dim = np.sqrt(((sg_ratio - 1.0) ** 2).mean(axis=0))
    flagged_cells = []
    for t in range(sg_ratio.shape[0]):
        for d in range(sg_ratio.shape[1]):
            r = sg_ratio[t, d]
            if r > 1.5 or r < 0.67:
                flagged_cells.append((t, d, float(sg_old[t, d]), float(sg_new[t, d]), float(r)))

    # ---- covariance / Cholesky diff ----
    Sig_old = L["Sigma"]
    Sig_new = N["Sigma"]
    frob_rel = float(np.linalg.norm(Sig_new - Sig_old) / (np.linalg.norm(Sig_old) + 1e-12))
    eig_old = np.sort(np.linalg.eigvalsh(Sig_old))[::-1]
    eig_new = np.sort(np.linalg.eigvalsh(Sig_new))[::-1]
    cond_old = float(eig_old[0] / max(eig_old[-1], 1e-30))
    cond_new = float(eig_new[0] / max(eig_new[-1], 1e-30))
    top5_old = [float(x) for x in eig_old[:5]]
    top5_new = [float(x) for x in eig_new[:5]]
    bot5_old = [float(x) for x in eig_old[-5:]]
    bot5_new = [float(x) for x in eig_new[-5:]]

    # ---- target-z impact on real chunks ----
    print(f"  Sampling {args.n_chunks_for_z} real chunks (seed={args.z_sample_seed}) "
          f"for z-impact comparison...")
    real = sample_real_chunks(args.root, args.name, args.chunk_size,
                              args.n_chunks_for_z, args.z_sample_seed)
    print(f"  Got {real.shape[0]} chunks, shape={real.shape}")

    z_old = (real - L["delta_mu"][None]) / np.maximum(L["delta_sigma"][None], 1e-12)
    z_new = (real - N["delta_mu"][None]) / np.maximum(N["delta_sigma"][None], 1e-12)
    max_z_per_chunk_old = np.abs(z_old).reshape(real.shape[0], -1).max(axis=1)
    max_z_per_chunk_new = np.abs(z_new).reshape(real.shape[0], -1).max(axis=1)

    def hist_buckets(vals: np.ndarray) -> dict:
        return {
            "n": int(len(vals)),
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "p99": float(np.percentile(vals, 99)),
            "max": float(vals.max()),
            "n_gt_3": int((vals > 3).sum()),
            "n_gt_5": int((vals > 5).sum()),
            "n_gt_10": int((vals > 10).sum()),
        }

    h_old = hist_buckets(max_z_per_chunk_old)
    h_new = hist_buckets(max_z_per_chunk_new)

    # ---- per-dim |z|>5 attribution on the real sample ----
    # For each dim d, count how many elements have |z_old|>5 vs |z_new|>5.
    attrib_old = {d: int((np.abs(z_old[:, :, d]) > 5).sum()) for d in range(ACTION_DIM)}
    attrib_new = {d: int((np.abs(z_new[:, :, d]) > 5).sum()) for d in range(ACTION_DIM)}

    # ---- dim 10 deep dive ----
    dim10_sigma_old = sg_old[:, 10].tolist()
    dim10_sigma_new = sg_new[:, 10].tolist()
    dim10_mu_old = L["delta_mu"][:, 10].tolist()
    dim10_mu_new = N["delta_mu"][:, 10].tolist()

    # ---- write report ----
    legacy_meta = {}
    new_meta = {}
    legacy_meta_path = os.path.join(legacy_dir, "meta.json")
    new_meta_path = os.path.join(new_dir, "meta.json")
    if os.path.exists(legacy_meta_path):
        with open(legacy_meta_path) as f:
            legacy_meta = json.load(f)
    if os.path.exists(new_meta_path):
        with open(new_meta_path) as f:
            new_meta = json.load(f)

    lines = []
    p = lines.append

    p(f"# Comparison Report — Legacy vs Full-Coverage Stats (`{args.name}`)\n")
    p("Generated by `tools/correlation_analysis/compare_stats.py`. "
      "**Read-only analysis** — neither stat set was modified.\n")

    p("## Inputs\n")
    p("| Field | Legacy | New (full-coverage random) |")
    p("|---|---|---|")
    p(f"| Directory | `{legacy_dir}` | `{new_dir}` |")
    p(f"| Episodes used | {legacy_meta.get('n_episodes', 'unknown')} | "
      f"{new_meta.get('n_episodes_used', 'unknown')} |")
    p(f"| Chunks used | {legacy_meta.get('n_chunks', 'unknown')} | "
      f"{new_meta.get('n_chunks', 'unknown')} |")
    p(f"| Sampling method | stride=5, max_chunks cap | "
      f"random, {new_meta.get('chunks_per_episode_target', '?')} per episode |")
    p(f"| Seed | (legacy seed=0, file-shuffle only) | seed={new_meta.get('seed', '?')} |")
    p("")

    p("## 1. `delta_mu` drift  [shape (30, 14)]\n")
    p(f"- **Max |Δμ|** across all (t, d): `{mu_max_abs:.4e}`")
    p(f"- **Per-dimension RMS Δμ**:")
    p("")
    p("| Dim | Type | RMS Δμ |")
    p("|---|---|---|")
    for d in range(ACTION_DIM):
        kind = "gripper (forced 0.5)" if d in GRIPPER_DIMS else "arm (delta)"
        p(f"| {d} | {kind} | `{mu_rms_per_dim[d]:.4e}` |")
    p("")
    p("**Top-10 (t, d) cells by |Δμ|:**\n")
    p("| Rank | t | d | Δμ (new − old) | μ_old | μ_new |")
    p("|---|---|---|---|---|---|")
    for i, (t, d, v) in enumerate(mu_top10, 1):
        p(f"| {i} | {t} | {d} | `{v:+.4e}` | `{L['delta_mu'][t,d]:+.4f}` | `{N['delta_mu'][t,d]:+.4f}` |")
    p("")

    p("## 2. `delta_sigma` drift  [shape (30, 14)]\n")
    p(f"- **Max σ ratio (new/old)**: `{max_ratio:.4f}`")
    p(f"- **Min σ ratio (new/old)**: `{min_ratio:.4f}`")
    p("")
    p("Per-dimension RMS of (ratio − 1):")
    p("")
    p("| Dim | Type | RMS(ratio−1) |")
    p("|---|---|---|")
    for d in range(ACTION_DIM):
        kind = "gripper (forced 0.5)" if d in GRIPPER_DIMS else "arm (delta)"
        p(f"| {d} | {kind} | `{rms_ratio_per_dim[d]:.4f}` |")
    p("")
    p(f"**Flagged cells** (ratio > 1.5× or < 0.67×): "
      f"`{len(flagged_cells)}` cells out of {sg_ratio.size}\n")
    if flagged_cells:
        p("| t | d | σ_old | σ_new | ratio |")
        p("|---|---|---|---|---|")
        for t, d, so, sn, r in flagged_cells[:50]:
            p(f"| {t} | {d} | `{so:.4f}` | `{sn:.4f}` | `{r:.3f}` |")
        if len(flagged_cells) > 50:
            p(f"\n... ({len(flagged_cells) - 50} more)\n")
    p("")

    p("## 3. Covariance Σ (= L Lᵀ) drift  [shape (420, 420)]\n")
    p(f"- **Relative Frobenius drift**: `‖Σ_new − Σ_old‖_F / ‖Σ_old‖_F = {frob_rel:.4f}`")
    p(f"- **Condition number (old)**: `{cond_old:.3e}`")
    p(f"- **Condition number (new)**: `{cond_new:.3e}`")
    p("")
    p("Top-5 eigenvalues:")
    p("")
    p("| Rank | λ_old | λ_new |")
    p("|---|---|---|")
    for i in range(5):
        p(f"| {i+1} | `{top5_old[i]:.4f}` | `{top5_new[i]:.4f}` |")
    p("")
    p("Bottom-5 eigenvalues (closest to zero):")
    p("")
    p("| Rank from bottom | λ_old | λ_new |")
    p("|---|---|---|")
    for i in range(5):
        p(f"| {i+1} | `{bot5_old[i]:.3e}` | `{bot5_new[i]:.3e}` |")
    p("")

    p(f"## 4. Target-z impact on {args.n_chunks_for_z} real chunks "
      f"(sampled with seed={args.z_sample_seed})\n")
    p("For each real chunk, computed `max |target_z|` under both stat sets. "
      "This predicts whether the loss-spike profile would change.\n")
    p("| Metric | Legacy stats | New stats |")
    p("|---|---|---|")
    p(f"| Mean max\\|z\\| | `{h_old['mean']:.3f}` | `{h_new['mean']:.3f}` |")
    p(f"| Median max\\|z\\| | `{h_old['median']:.3f}` | `{h_new['median']:.3f}` |")
    p(f"| p95 max\\|z\\| | `{h_old['p95']:.3f}` | `{h_new['p95']:.3f}` |")
    p(f"| p99 max\\|z\\| | `{h_old['p99']:.3f}` | `{h_new['p99']:.3f}` |")
    p(f"| Max max\\|z\\| | `{h_old['max']:.3f}` | `{h_new['max']:.3f}` |")
    p(f"| # chunks with max\\|z\\| > 3 | `{h_old['n_gt_3']} / {h_old['n']}` | "
      f"`{h_new['n_gt_3']} / {h_new['n']}` |")
    p(f"| # chunks with max\\|z\\| > 5 | `{h_old['n_gt_5']} / {h_old['n']}` | "
      f"`{h_new['n_gt_5']} / {h_new['n']}` |")
    p(f"| # chunks with max\\|z\\| > 10 | `{h_old['n_gt_10']} / {h_old['n']}` | "
      f"`{h_new['n_gt_10']} / {h_new['n']}` |")
    p("")
    p("**Per-dimension attribution: number of elements with |z| > 5** (in the sampled real data):\n")
    p("| Dim | Type | n |z|>5 (legacy) | n |z|>5 (new) |")
    p("|---|---|---|---|")
    for d in range(ACTION_DIM):
        kind = "gripper" if d in GRIPPER_DIMS else "arm"
        p(f"| {d} | {kind} | `{attrib_old[d]}` | `{attrib_new[d]}` |")
    p("")

    p("## 5. Dim-10 deep dive (the spike-driving dimension)\n")
    p("Per-timestep σ for dim 10 (was the primary spike source in the diagnosis):\n")
    p("| t | σ_old | σ_new | ratio (new/old) |")
    p("|---|---|---|---|")
    for t in range(args.chunk_size):
        so, sn = dim10_sigma_old[t], dim10_sigma_new[t]
        p(f"| {t} | `{so:.4f}` | `{sn:.4f}` | `{(sn/max(so,1e-12)):.3f}` |")
    p("")
    p("Per-timestep μ for dim 10:\n")
    p("| t | μ_old | μ_new | Δ (new − old) |")
    p("|---|---|---|---|")
    for t in range(args.chunk_size):
        mo, mn = dim10_mu_old[t], dim10_mu_new[t]
        p(f"| {t} | `{mo:+.4f}` | `{mn:+.4f}` | `{(mn-mo):+.4f}` |")
    p("")

    p("## Bottom line\n")
    if max(abs(max_ratio - 1.0), abs(min_ratio - 1.0)) > 0.5 or frob_rel > 0.3:
        p("- **Substantial drift detected.** Either σ or Σ moved meaningfully when using "
          "all 24,500 episodes vs the legacy ~3% sample. The on-disk stats may be biased "
          "by the legacy generator's small-coverage sampling.\n")
    elif max(abs(max_ratio - 1.0), abs(min_ratio - 1.0)) > 0.2 or frob_rel > 0.15:
        p("- **Moderate drift.** Some dims/cells differ by ≥20%. Examine the flagged cells "
          "and dim-10 deep dive above. Whether this matters for training is a separate "
          "decision (out of scope here).\n")
    else:
        p("- **Minor drift only.** The legacy stats are reasonably close to the full-coverage "
          "stats. The loss spikes are unlikely to be due to stat sampling — they are real "
          "data outliers that exist in any chunk distribution.\n")

    if h_new["n_gt_5"] < h_old["n_gt_5"] * 0.5:
        p("- **Target-z impact:** the new stats would substantially reduce the rate of "
          "|z| > 5 outliers — suggesting the legacy σ was underestimated.\n")
    elif h_new["n_gt_5"] > h_old["n_gt_5"] * 1.5:
        p("- **Target-z impact:** the new stats would substantially INCREASE the rate of "
          "|z| > 5 outliers — suggesting the legacy σ was overestimated (rare).\n")
    else:
        p("- **Target-z impact:** comparable spike rate under both stat sets. The spike "
          "behaviour is dataset-intrinsic, not a stats artifact.\n")

    p("\n---\n*Report generated by `compare_stats.py` against legacy `norm_stats_delta/` "
      f"and new `{args.new_subdir}/`.*\n")

    with open(args.out_report, "w") as f:
        f.write("\n".join(lines))
    print(f"\n  → Wrote report to {args.out_report}")
    print(f"  Frob drift     : {frob_rel:.4f}")
    print(f"  Max σ ratio    : {max_ratio:.4f}")
    print(f"  Min σ ratio    : {min_ratio:.4f}")
    print(f"  Flagged cells  : {len(flagged_cells)}")
    print(f"  max|z|>5 chunks (legacy/new): {h_old['n_gt_5']}/{h_old['n']}  vs  "
          f"{h_new['n_gt_5']}/{h_new['n']}")


if __name__ == "__main__":
    main()
