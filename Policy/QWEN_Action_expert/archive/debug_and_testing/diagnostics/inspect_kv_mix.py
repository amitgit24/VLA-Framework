#!/usr/bin/env python3
"""
Inspect KVMixedLayerTransform parameters at one or more checkpoints.

Goal: diagnose whether the action expert has actually learned to use the VLM's
per-layer K/V cache, or whether the mix has collapsed back to (or away from)
identity. Init is identity for both k_coeffs and v_coeffs (shape [L_e, L_v]),
and zeros for k_bias / v_bias (shape [L_e, kv_dim]).

What we measure (per checkpoint):
  - Frobenius norms of coeffs and biases
  - ||coeffs - I||_F                      (drift from identity init)
  - mean |diagonal|, mean |off-diagonal|  (does the expert still copy the
                                           same-index VLM layer or has it
                                           started mixing?)
  - off-diag / diag ratio                 (>1 means mixing dominates)
  - per-expert-layer row stats (the row that produces expert layer i)
                                          → which VLM layers does layer i pull
                                          from, and how concentrated is that?
  - bias L2 per expert layer              (is bias adding non-trivial signal?)
  - top-k VLM contributors per expert layer

If two checkpoints are passed, also reports DELTAS between them — particularly
useful for "did anything change between 13k and 17k" with the A2/A4 recipe.

Usage
-----
    python scripts/inspect_kv_mix.py \
        checkpoints/qwen_action_expert_b1k_300m_28layer/checkpoint-13000 \
        checkpoints/qwen_action_expert_b1k_300m_28layer/checkpoint-17000

    # Optional: save heatmaps as PNGs
    python scripts/inspect_kv_mix.py <ckpt1> <ckpt2> --save-plots out_dir/
"""

from __future__ import annotations
import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _resolve_path(path: str) -> str:
    """Allow the user to pass either the checkpoint dir or the .pth file."""
    if os.path.isdir(path):
        cand = os.path.join(path, "mixed_transform.pth")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"No mixed_transform.pth in {path}")
        return cand
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def load_kv_mix(path: str) -> Dict[str, torch.Tensor]:
    sd = torch.load(_resolve_path(path), map_location="cpu", weights_only=True)
    expected = {"k_coeffs", "v_coeffs", "k_bias", "v_bias"}
    missing = expected - set(sd.keys())
    if missing:
        raise KeyError(f"{path} missing keys: {missing}")
    return {k: sd[k].float() for k in expected}


# ---------------------------------------------------------------------------
# Statistics on a single coefficient matrix
# ---------------------------------------------------------------------------

def coeff_stats(C: torch.Tensor) -> Dict[str, float]:
    """C has shape [L_expert, L_vlm]; init = identity (when sizes match)."""
    L_e, L_v = C.shape
    I = torch.eye(L_e, L_v)

    diag = torch.diagonal(C[: min(L_e, L_v), : min(L_e, L_v)])
    off_mask = 1 - torch.eye(L_e, L_v)
    off = C * off_mask

    return {
        "shape": tuple(C.shape),
        "fro_norm": float(C.norm().item()),
        "drift_from_identity": float((C - I).norm().item()),
        "mean_abs_diag": float(diag.abs().mean().item()),
        "mean_abs_offdiag": float(off.abs().sum().item() / max(off_mask.sum().item(), 1)),
        "max_abs_offdiag": float(off.abs().max().item()),
        "diag_min": float(diag.min().item()),
        "diag_max": float(diag.max().item()),
        "diag_mean": float(diag.mean().item()),
    }


def bias_stats(B: torch.Tensor) -> Dict[str, float]:
    """B has shape [L_expert, kv_dim]; init = 0."""
    per_layer_l2 = B.norm(dim=-1)
    return {
        "shape": tuple(B.shape),
        "fro_norm": float(B.norm().item()),
        "max_abs": float(B.abs().max().item()),
        "per_layer_l2_mean": float(per_layer_l2.mean().item()),
        "per_layer_l2_max": float(per_layer_l2.max().item()),
        "per_layer_l2_min": float(per_layer_l2.min().item()),
    }


def per_row_topk(C: torch.Tensor, k: int = 3) -> List[List[Tuple[int, float]]]:
    """For each expert layer (row), report top-k VLM-layer contributors by |coeff|."""
    out = []
    abs_c = C.abs()
    topv, topi = torch.topk(abs_c, k=min(k, C.shape[-1]), dim=-1)
    for row in range(C.shape[0]):
        out.append([(int(topi[row, j].item()), float(C[row, topi[row, j]].item()))
                    for j in range(topv.shape[1])])
    return out


def row_concentration(C: torch.Tensor) -> torch.Tensor:
    """Per row, |C_ii| / ||C_i||_1 — fraction of L1 mass on the diagonal entry.
    1.0 = pure copy of same-index VLM layer; small = heavy mixing."""
    L_e, L_v = C.shape
    L = min(L_e, L_v)
    rows = C[:L].abs()
    diag = rows.diagonal()
    l1 = rows.sum(dim=-1).clamp_min(1e-12)
    return diag / l1


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(d: Dict[str, float]) -> str:
    parts = []
    for k, v in d.items():
        if isinstance(v, tuple):
            parts.append(f"{k}={v}")
        else:
            parts.append(f"{k}={v:.4f}")
    return "  ".join(parts)


def report_single(tag: str, sd: Dict[str, torch.Tensor], topk: int = 3) -> None:
    print(f"\n========== {tag} ==========")
    for name in ("k_coeffs", "v_coeffs"):
        C = sd[name]
        s = coeff_stats(C)
        print(f"\n[{name}] {_fmt(s)}")
        conc = row_concentration(C)
        print(f"  diagonal-mass-fraction: mean={conc.mean().item():.3f} "
              f"min={conc.min().item():.3f} max={conc.max().item():.3f}")
        # Show first / mid / last row top-k to keep output skimmable
        L_e = C.shape[0]
        rows_to_show = sorted({0, L_e // 2, L_e - 1})
        topk_per_row = per_row_topk(C, k=topk)
        for r in rows_to_show:
            picks = ", ".join(f"vlm[{i}]={c:+.3f}" for i, c in topk_per_row[r])
            print(f"  expert_layer[{r:2d}] top-{topk}: {picks}")

    for name in ("k_bias", "v_bias"):
        B = sd[name]
        s = bias_stats(B)
        print(f"\n[{name}] {_fmt(s)}")


def report_delta(tag_a: str, sd_a: Dict[str, torch.Tensor],
                 tag_b: str, sd_b: Dict[str, torch.Tensor]) -> None:
    print(f"\n========== DELTA  {tag_b}  -  {tag_a} ==========")
    for name in ("k_coeffs", "v_coeffs", "k_bias", "v_bias"):
        delta = sd_b[name] - sd_a[name]
        cos = torch.nn.functional.cosine_similarity(
            sd_a[name].flatten().unsqueeze(0),
            sd_b[name].flatten().unsqueeze(0),
        ).item()
        print(f"[{name}] ||Δ||_F={delta.norm().item():.4f}  "
              f"max|Δ|={delta.abs().max().item():.4f}  "
              f"cos(a,b)={cos:.6f}  "
              f"||a||={sd_a[name].norm().item():.4f}  "
              f"||b||={sd_b[name].norm().item():.4f}")


# ---------------------------------------------------------------------------
# Optional plotting (heatmaps + bias L2 bars)
# ---------------------------------------------------------------------------

# [REVERTIBLE: A6-diag — 2026-05-02]
# Persist the raw matrices + the printed stats to plain text files so
# different checkpoints can be diff'd directly. Reuses the existing
# coeff_stats / per_row_topk / bias_stats helpers above so the summary text
# matches what report_single() prints to stdout. To revert, delete this
# function and the --save-txt argument in main().
def save_txt(tag: str, sd: Dict[str, torch.Tensor], out_dir: str, topk: int = 3) -> None:
    """Dump k_coeffs/v_coeffs/k_bias/v_bias and a stats summary as text.

    Creates `<out_dir>/<tag>/{k_coeffs,v_coeffs,k_bias,v_bias}.txt` plus a
    `summary.txt` that mirrors `report_single` output. Matrix files use
    `np.savetxt` with %.6f; bias files (which are wide, [L_e, kv_dim]) get
    %.4e to keep file size sane.
    """
    sub = os.path.join(out_dir, tag)
    os.makedirs(sub, exist_ok=True)
    fmts = {
        "k_coeffs": "%.6f",
        "v_coeffs": "%.6f",
        "k_bias": "%.4e",
        "v_bias": "%.4e",
    }
    for name, fmt in fmts.items():
        out = os.path.join(sub, f"{name}.txt")
        np.savetxt(out, sd[name].numpy(), fmt=fmt)
        print(f"  saved {out}")

    # Human-readable stats summary, mirrors report_single.
    summary_path = os.path.join(sub, "summary.txt")
    lines: List[str] = []
    lines.append(f"========== {tag} ==========")
    for name in ("k_coeffs", "v_coeffs"):
        C = sd[name]
        s = coeff_stats(C)
        lines.append(f"\n[{name}] " + _fmt(s))
        conc = row_concentration(C)
        lines.append(f"  diagonal-mass-fraction: mean={conc.mean().item():.3f} "
                     f"min={conc.min().item():.3f} max={conc.max().item():.3f}")
        topk_per_row = per_row_topk(C, k=topk)
        for r, picks in enumerate(topk_per_row):
            picks_s = ", ".join(f"vlm[{i}]={c:+.3f}" for i, c in picks)
            lines.append(f"  expert_layer[{r:2d}] top-{topk}: {picks_s}")
    for name in ("k_bias", "v_bias"):
        s = bias_stats(sd[name])
        lines.append(f"\n[{name}] " + _fmt(s))
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {summary_path}")


def save_plots(tag: str, sd: Dict[str, torch.Tensor], out_dir: str) -> None:
    import matplotlib  # noqa
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    for name in ("k_coeffs", "v_coeffs"):
        C = sd[name].numpy()
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        # Raw coeffs heatmap
        vmax = float(np.abs(C).max())
        im0 = axes[0].imshow(C, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        axes[0].set_title(f"{name}  (raw)")
        axes[0].set_xlabel("VLM layer (j)")
        axes[0].set_ylabel("Expert layer (i)")
        fig.colorbar(im0, ax=axes[0])
        # Drift from identity
        I = np.eye(*C.shape)
        D = C - I
        vmax_d = float(np.abs(D).max())
        im1 = axes[1].imshow(D, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, aspect="auto")
        axes[1].set_title(f"{name} - I  (drift from identity)")
        axes[1].set_xlabel("VLM layer (j)")
        fig.colorbar(im1, ax=axes[1])
        fig.suptitle(f"{tag} :: {name}")
        fig.tight_layout()
        out = os.path.join(out_dir, f"{tag}_{name}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  saved {out}")

    for name in ("k_bias", "v_bias"):
        B = sd[name]
        per_layer_l2 = B.norm(dim=-1).numpy()
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.bar(range(B.shape[0]), per_layer_l2)
        ax.set_title(f"{tag} :: {name}  ||row||_2 per expert layer  (init=0)")
        ax.set_xlabel("Expert layer")
        ax.set_ylabel("L2 norm")
        fig.tight_layout()
        out = os.path.join(out_dir, f"{tag}_{name}_per_layer_l2.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  saved {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+",
                    help="One or more checkpoint dirs (or direct mixed_transform.pth paths)")
    ap.add_argument("--topk", type=int, default=3,
                    help="How many top contributors per expert layer to print")
    ap.add_argument("--save-plots", type=str, default=None,
                    help="If set, write heatmaps + bias bars to this directory")
    # [REVERTIBLE: A6-diag — 2026-05-02]
    ap.add_argument("--save-txt", type=str, default=None,
                    help="If set, write raw k_coeffs/v_coeffs/k_bias/v_bias matrices "
                         "and a stats summary as plain text under <DIR>/<ckpt-tag>/. "
                         "Useful for diff'ing matrices across checkpoints.")
    args = ap.parse_args()

    loaded: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    for p in args.checkpoints:
        tag = os.path.basename(os.path.normpath(p)) or p
        sd = load_kv_mix(p)
        loaded.append((tag, sd))
        report_single(tag, sd, topk=args.topk)
        if args.save_plots is not None:
            save_plots(tag, sd, args.save_plots)
        # [REVERTIBLE: A6-diag — 2026-05-02]
        if args.save_txt is not None:
            save_txt(tag, sd, args.save_txt, topk=args.topk)

    # Pairwise deltas (consecutive pairs)
    for (tag_a, sd_a), (tag_b, sd_b) in zip(loaded, loaded[1:]):
        report_delta(tag_a, sd_a, tag_b, sd_b)


if __name__ == "__main__":
    main()
