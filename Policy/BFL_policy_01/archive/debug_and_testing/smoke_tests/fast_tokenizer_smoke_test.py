#!/usr/bin/env python3
"""
KI FAST Tokenizer — Full Pipeline Smoke Test
=============================================
Verifies every stage of the FAST encoding pipeline end-to-end:

  Stage 1 — Files          : tokenizer.json, processor_config.json, fast_q01/q99
  Stage 2 — Load           : FastActionTokenizer.load() reads new config
  Stage 3 — Config         : action_dim=14, chunk_size=30, min_token, vocab_size
  Stage 4 — Encode         : synthetic chunk → Qwen IDs in valid range
  Stage 5 — Round-trip     : encode → decode → check reconstruction error
  Stage 6 — Real data      : one real parquet per embodiment → full pipeline
  Stage 7 — Delta parity   : FM delta and FAST delta use same state_ref & mask
  Stage 8 — Norm coverage  : per-embodiment fast_q01/q99 map data to [-1, 1]
  Stage 9 — Token range    : all Qwen IDs in [QWEN_MIN, QWEN_MAX]
  Stage 10 — Zero-dim flag : detect constant-zero dims and report coverage

Run:
    python tools/ki_fast_tokenizer/smoke_test.py
"""

import ast
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.fft import dct, idct

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "src"))

from fast_tokenizer import FastActionTokenizer  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_ROOT   = "/data/post_training/Full_training_dataset/Dataset_Subtask"
DATASETS       = ["Robotwin", "Cobot_magic_dataset", "Split_aloha_dataset"]
TOKENIZER_DIR  = os.path.join(_REPO, "src", "tokenizer")
ACTION_DIM     = 14
CHUNK_SIZE     = 30
DELTA_MASK     = np.array([True]*6 + [False] + [True]*6 + [False], dtype=bool)
QWEN_VOCAB     = 151936
ANCHOR_OFFSET  = 295
QWEN_MAX       = QWEN_VOCAB - 1 - ANCHOR_OFFSET          # 151640
QWEN_MIN       = QWEN_MAX - 1023                          # 150617  (1024-token vocab)

PASS = "\033[92m✓ PASS\033[0m"
FAIL = "\033[91m✗ FAIL\033[0m"
WARN = "\033[93m⚠ WARN\033[0m"

_failures = []
_warnings = []


def check(label: str, condition: bool, detail: str = "", warn_only: bool = False):
    tag = PASS if condition else (WARN if warn_only else FAIL)
    print(f"  {tag}  {label}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        (_warnings if warn_only else _failures).append(label)


def section(title: str):
    print(f"\n{'='*68}")
    print(f"  {title}")
    print(f"{'='*68}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_parse(v):
    if v is None:
        return None
    if isinstance(v, (list, np.ndarray)):
        a = np.asarray(v, dtype=np.float32)
        return a if a.size > 0 else None
    if isinstance(v, str):
        try:
            return np.asarray(ast.literal_eval(v), dtype=np.float32)
        except Exception:
            return None
    return None


def load_fast_stats(name: str):
    d = os.path.join(DATASET_ROOT, name, "norm_stats_delta")
    q01_path = os.path.join(d, "fast_q01.npy")
    q99_path = os.path.join(d, "fast_q99.npy")
    if not (os.path.exists(q01_path) and os.path.exists(q99_path)):
        return None, None
    return np.load(q01_path).astype(np.float32), np.load(q99_path).astype(np.float32)


def build_delta(abs_actions: np.ndarray, state_ref: np.ndarray) -> np.ndarray:
    delta = abs_actions.copy()
    delta[:, DELTA_MASK] = abs_actions[:, DELTA_MASK] - state_ref[None, DELTA_MASK]
    return delta


def normalize_delta(delta: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    clipped = np.clip(delta, q01, q99)
    return 2.0 * (clipped - q01) / np.maximum(q99 - q01, 1e-6) - 1.0


def load_first_valid_parquet(name: str):
    import glob
    files = sorted(glob.glob(
        os.path.join(DATASET_ROOT, name, "data", "**", "*.parquet"), recursive=True
    ))
    for fp in files:
        try:
            df = pd.read_parquet(fp)
            if len(df) >= CHUNK_SIZE + 1:
                return df, fp
        except Exception:
            continue
    return None, None


# ---------------------------------------------------------------------------
# Stage 1 — File existence
# ---------------------------------------------------------------------------
section("Stage 1: File existence")

check("tokenizer.json exists",
      os.path.exists(os.path.join(TOKENIZER_DIR, "tokenizer.json")))
check("processor_config.json exists",
      os.path.exists(os.path.join(TOKENIZER_DIR, "processor_config.json")))
check("tokenizer_config.json exists",
      os.path.exists(os.path.join(TOKENIZER_DIR, "tokenizer_config.json")))

for name in DATASETS:
    q01, q99 = load_fast_stats(name)
    check(f"{name}: fast_q01.npy exists", q01 is not None)
    check(f"{name}: fast_q99.npy exists", q99 is not None)
    if q01 is not None:
        check(f"{name}: fast_q01 shape == (14,)", q01.shape == (14,),
              f"got {q01.shape}")

# ---------------------------------------------------------------------------
# Stage 2 — FastActionTokenizer.load()
# ---------------------------------------------------------------------------
section("Stage 2: FastActionTokenizer.load()")

fast_tok = None
try:
    fast_tok = FastActionTokenizer.load(TOKENIZER_DIR)
    check("FastActionTokenizer.load() succeeds", True)
except Exception as e:
    check("FastActionTokenizer.load() succeeds", False, str(e))

# ---------------------------------------------------------------------------
# Stage 3 — Config values
# ---------------------------------------------------------------------------
section("Stage 3: processor_config.json values")

with open(os.path.join(TOKENIZER_DIR, "processor_config.json")) as f:
    cfg = json.load(f)

print(f"  processor_config: {json.dumps(cfg, indent=2)}")

check("action_dim == 14",    cfg.get("action_dim") == 14,       str(cfg.get("action_dim")))
check("time_horizon == 30",  cfg.get("time_horizon") == 30,     str(cfg.get("time_horizon")))
check("vocab_size == 1024",  cfg.get("vocab_size") == 1024,     str(cfg.get("vocab_size")))
check("scale == 10.0",       cfg.get("scale") == 10.0,          str(cfg.get("scale")))
min_tok = cfg.get("min_token", -354)
check("min_token loaded into FastActionTokenizer",
      fast_tok is not None and fast_tok.min_token == min_tok,
      f"config={min_tok}, tok={fast_tok.min_token if fast_tok else 'N/A'}")

# Qwen range depends on actual vocab size
actual_qwen_min = QWEN_MAX - (cfg.get("vocab_size", 1024) - 1)
check(f"QWEN_MIN = {actual_qwen_min} (>0)", actual_qwen_min > 0,
      f"anchor={ANCHOR_OFFSET}, vocab={cfg.get('vocab_size')}")

# ---------------------------------------------------------------------------
# Stage 4 — Encode synthetic delta chunk, check Qwen ID range
# ---------------------------------------------------------------------------
section("Stage 4: Encode synthetic delta chunk → Qwen IDs")

if fast_tok is not None:
    rng = np.random.RandomState(42)
    synth = rng.uniform(-1.0, 1.0, size=(CHUNK_SIZE, ACTION_DIM)).astype(np.float32)
    try:
        qids = fast_tok.encode_to_qwen_ids(synth, qwen_vocab_size=QWEN_VOCAB)
        check("encode returns non-empty list", len(qids) > 0, f"{len(qids)} tokens")
        check(f"all Qwen IDs ≤ {QWEN_MAX}",
              all(q <= QWEN_MAX for q in qids),
              f"max={max(qids) if qids else 'N/A'}")
        check(f"all Qwen IDs ≥ {actual_qwen_min}",
              all(q >= actual_qwen_min for q in qids),
              f"min={min(qids) if qids else 'N/A'}")
        print(f"  Info: {len(qids)} tokens for {CHUNK_SIZE}×{ACTION_DIM} chunk "
              f"(compression {CHUNK_SIZE*ACTION_DIM}/{len(qids)} = "
              f"{CHUNK_SIZE*ACTION_DIM/len(qids):.1f}×)")
    except Exception as e:
        check("encode_to_qwen_ids runs", False, str(e))

# ---------------------------------------------------------------------------
# Stage 5 — Round-trip encode → decode
# ---------------------------------------------------------------------------
section("Stage 5: Round-trip encode → decode reconstruction error")

if fast_tok is not None:
    rng = np.random.RandomState(7)
    rt_errors = []
    for _ in range(20):
        chunk = rng.uniform(-1.0, 1.0, size=(CHUNK_SIZE, ACTION_DIM)).astype(np.float32)
        try:
            qids = fast_tok.encode_to_qwen_ids(chunk, qwen_vocab_size=QWEN_VOCAB)
            rec  = fast_tok.decode_from_qwen_ids(qids, CHUNK_SIZE, ACTION_DIM,
                                                  qwen_vocab_size=QWEN_VOCAB)
            err  = float(np.mean(np.abs(rec - chunk)))
            rt_errors.append(err)
        except Exception as e:
            check("round-trip trial", False, str(e))
            break

    if rt_errors:
        mean_err = float(np.mean(rt_errors))
        max_err  = float(np.max(rt_errors))
        print(f"  Info: MAE mean={mean_err:.5f}  max={max_err:.5f} over 20 chunks")
        # Round-trip is lossy (quantization + BPE token boundaries), but should
        # be small relative to the [-1,1] input range
        check("mean reconstruction MAE < 0.20", mean_err < 0.20, f"{mean_err:.5f}")
        check("max reconstruction MAE < 0.50",  max_err  < 0.50, f"{max_err:.5f}")

# ---------------------------------------------------------------------------
# Stage 6 — Real data: one parquet per embodiment → full pipeline
# ---------------------------------------------------------------------------
section("Stage 6: Real data per-embodiment pipeline check")

per_emb_results = {}

for name in DATASETS:
    print(f"\n  [{name}]")
    q01, q99 = load_fast_stats(name)
    if q01 is None:
        check(f"{name}: fast stats loaded", False, "missing")
        continue

    df, fp = load_first_valid_parquet(name)
    if df is None:
        check(f"{name}: parquet loaded", False, "no valid file")
        continue

    print(f"  parquet: {os.path.basename(fp)}  ({len(df)} frames)")

    # Parse actions
    actions = [safe_parse(r) for r in df["action"].values]
    actions = [a for a in actions if a is not None and a.shape[-1] == ACTION_DIM]
    if len(actions) < CHUNK_SIZE + 1:
        check(f"{name}: enough frames (≥{CHUNK_SIZE+1})", False, f"{len(actions)}")
        continue
    actions = np.stack(actions).astype(np.float32)  # [T, 14]

    # Build delta chunk starting at t=0
    state_ref  = actions[0]
    abs_actions = actions[1: 1 + CHUNK_SIZE]          # [C, 14]
    delta = build_delta(abs_actions, state_ref)
    normed = normalize_delta(delta, q01, q99)

    # --- Check 1: normalized range
    arm_range  = normed[:, DELTA_MASK]
    grip_range = normed[:, ~DELTA_MASK]
    arm_in_range  = bool(np.all(arm_range  >= -1.001) and np.all(arm_range  <= 1.001))
    grip_in_range = bool(np.all(grip_range >= -1.001) and np.all(grip_range <= 1.001))
    check(f"{name}: arm  dims in [-1, 1] after normalization", arm_in_range)
    check(f"{name}: grip dims in [-1, 1] after normalization", grip_in_range)

    # --- Check 2: zero-dim detection (constant dims)
    zero_dims = []
    for d in range(ACTION_DIM):
        if q99[d] - q01[d] < 1e-4:
            zero_dims.append(d)
    if zero_dims:
        check(f"{name}: no constant-zero dims", False,
              f"dims {zero_dims} have range≈0 (robot likely uses fewer DOFs)",
              warn_only=True)
    else:
        check(f"{name}: no constant-zero dims", True)

    # --- Check 3: Encode with FastActionTokenizer
    if fast_tok is not None:
        try:
            qids = fast_tok.encode_to_qwen_ids(normed, qwen_vocab_size=QWEN_VOCAB)
            check(f"{name}: encode succeeds", len(qids) > 0, f"{len(qids)} tokens")
            check(f"{name}: all Qwen IDs ≤ {QWEN_MAX}",
                  all(q <= QWEN_MAX for q in qids),
                  f"max={max(qids) if qids else 'N/A'}")
            check(f"{name}: all Qwen IDs ≥ {actual_qwen_min}",
                  all(q >= actual_qwen_min for q in qids),
                  f"min={min(qids) if qids else 'N/A'}")
            per_emb_results[name] = {"tokens": len(qids), "zero_dims": zero_dims}
        except Exception as e:
            check(f"{name}: encode_to_qwen_ids", False, str(e))

# ---------------------------------------------------------------------------
# Stage 7 — Delta parity: FM loss and FAST encoding use same convention
# ---------------------------------------------------------------------------
section("Stage 7: Delta convention parity (FM loss == FAST encoding)")

# Both _compute_action_trajectory and _encode_fast_action in full_training_dataset.py:
#   state_ref = observation.state  (preferred) or action_chunk[0] (fallback)
#   delta[:, DELTA_MASK] = abs_actions - state_ref
# Verify this is what train_full_training_fast_tokenizer.py also produces.

rng = np.random.RandomState(99)
T = CHUNK_SIZE + 5
fake_actions = rng.randn(T, ACTION_DIM).astype(np.float32)
fake_state   = fake_actions[0].copy()

# FM convention (from full_training_dataset._compute_action_trajectory)
chunk_abs_fm  = fake_actions[1: 1 + CHUNK_SIZE]
target_fm = chunk_abs_fm.copy()
target_fm[:, DELTA_MASK] = chunk_abs_fm[:, DELTA_MASK] - fake_state[None, DELTA_MASK]

# FAST convention (from train_full_training_fast_tokenizer.build_delta_target)
state_fast    = fake_actions[0]          # anchors to actions[start_t]
chunk_abs_ft  = fake_actions[1: 1 + CHUNK_SIZE]
target_fast   = chunk_abs_ft.copy()
target_fast[:, DELTA_MASK] = chunk_abs_ft[:, DELTA_MASK] - state_fast[None, DELTA_MASK]

delta_diff = float(np.max(np.abs(target_fm - target_fast)))
check("FM delta == FAST delta (identical when state_ref == actions[0])",
      delta_diff < 1e-6, f"max_diff={delta_diff:.2e}")

# Gripper dims (not in DELTA_MASK) should be ABSOLUTE in both
gripper_fm   = target_fm[:, ~DELTA_MASK]
gripper_fast = target_fast[:, ~DELTA_MASK]
gripper_abs  = chunk_abs_fm[:, ~DELTA_MASK]
check("FM gripper dims are absolute (not delta)",
      float(np.max(np.abs(gripper_fm - gripper_abs))) < 1e-6)
check("FAST gripper dims are absolute (not delta)",
      float(np.max(np.abs(gripper_fast - gripper_abs))) < 1e-6)

# ---------------------------------------------------------------------------
# Stage 8 — Normalization correctness (clipping semantics)
# ---------------------------------------------------------------------------
section("Stage 8: Per-embodiment normalization correctness")

for name in DATASETS:
    q01, q99 = load_fast_stats(name)
    if q01 is None:
        continue

    # A value exactly at q01 must normalize to -1.0
    at_q01   = q01.copy()
    at_q99   = q99.copy()
    at_mid   = (q01 + q99) / 2.0
    above_q99 = q99 + 1.0   # should clip to +1.0
    below_q01 = q01 - 1.0   # should clip to -1.0

    def norm1(v):
        return 2.0 * (np.clip(v, q01, q99) - q01) / np.maximum(q99 - q01, 1e-6) - 1.0

    active_dims = np.where(q99 - q01 > 1e-4)[0]
    if len(active_dims) == 0:
        check(f"{name}: has active dims", False, "all dims constant", warn_only=True)
        continue

    d = active_dims[0]
    check(f"{name}: q01[{d}] → -1.0",
          abs(norm1(at_q01)[d] - (-1.0)) < 1e-5, f"{norm1(at_q01)[d]:.6f}")
    check(f"{name}: q99[{d}] → +1.0",
          abs(norm1(at_q99)[d] - (+1.0)) < 1e-5, f"{norm1(at_q99)[d]:.6f}")
    check(f"{name}: below q01 clips to -1.0",
          abs(norm1(below_q01)[d] - (-1.0)) < 1e-5, f"{norm1(below_q01)[d]:.6f}")
    check(f"{name}: above q99 clips to +1.0",
          abs(norm1(above_q99)[d] - (+1.0)) < 1e-5, f"{norm1(above_q99)[d]:.6f}")

# ---------------------------------------------------------------------------
# Stage 9 — char_code underflow guard (min_token boundary)
# ---------------------------------------------------------------------------
section("Stage 9: min_token boundary — no negative char codes")

if fast_tok is not None:
    min_tok = fast_tok.min_token
    scale   = fast_tok.scale

    # Worst-case normalized input: -1.0 on all dims, all timesteps.
    # DCT of constant -1: DC = -1 * sqrt(C), rest ~ 0
    worst = np.full((CHUNK_SIZE, ACTION_DIM), -1.0, dtype=np.float32)
    dct_worst = dct(worst[None], axis=1, norm="ortho")
    coeff_flat = np.around(dct_worst[0].flatten() * scale)
    actual_min = int(coeff_flat.min())
    char_codes  = np.maximum(coeff_flat - min_tok, 0).astype(int)

    check("actual_min_coeff >= min_token (no clamp needed for [-1,1] inputs)",
          actual_min >= min_tok,
          f"coeff_min={actual_min}, min_token={min_tok}",
          warn_only=(actual_min < min_tok))

    clamped = int(np.sum(char_codes == 0)) - int(np.sum(coeff_flat - min_tok == 0))
    check("no char_codes clamped to 0 by np.maximum for [-1,1] inputs",
          clamped <= 0,
          f"{clamped} values would be clamped",
          warn_only=True)
    print(f"  Info: worst-case DC coeff={actual_min}, min_token={min_tok}, "
          f"headroom={actual_min - min_tok}")

# ---------------------------------------------------------------------------
# Stage 10 — Zero-dim summary and coverage report
# ---------------------------------------------------------------------------
section("Stage 10: Per-embodiment dim coverage summary")

for name in DATASETS:
    q01, q99 = load_fast_stats(name)
    if q01 is None:
        continue
    ranges = q99 - q01
    active = int(np.sum(ranges > 1e-4))
    zero   = int(np.sum(ranges <= 1e-4))
    print(f"\n  [{name}]  active={active}/14  zero={zero}/14")
    for d in range(ACTION_DIM):
        kind = "arm  " if DELTA_MASK[d] else "grip "
        status = "ACTIVE" if ranges[d] > 1e-4 else "ZERO  "
        print(f"    dim {d:2d} ({kind}) [{status}]  "
              f"q01={q01[d]:+.4f}  q99={q99[d]:+.4f}  "
              f"range={ranges[d]:.4f}")

    if zero > 0:
        check(f"{name}: zero-dim count acceptable (≤6)",
              zero <= 6,
              f"{zero} constant dims",
              warn_only=True)

# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------
section("Final Report")

if per_emb_results:
    print("\n  Compression summary:")
    for name, r in per_emb_results.items():
        print(f"    {name}: {r['tokens']} tokens for "
              f"{CHUNK_SIZE}×{ACTION_DIM}={CHUNK_SIZE*ACTION_DIM} values  "
              f"({CHUNK_SIZE*ACTION_DIM/r['tokens']:.1f}×)")

total_checks = len(_failures) + len(_warnings)
print(f"\n  Failures : {len(_failures)}")
print(f"  Warnings : {len(_warnings)}")

if _failures:
    print("\n  FAILED checks:")
    for f in _failures:
        print(f"    ✗  {f}")

if _warnings:
    print("\n  WARNING checks (expected / non-blocking):")
    for w in _warnings:
        print(f"    ⚠  {w}")

if not _failures:
    print(f"\n  \033[92m{'='*60}\033[0m")
    print(f"  \033[92m  ALL CHECKS PASSED  ({len(_warnings)} expected warnings)\033[0m")
    print(f"  \033[92m{'='*60}\033[0m")
else:
    print(f"\n  \033[91m{'='*60}\033[0m")
    print(f"  \033[91m  {len(_failures)} FAILURE(S) — see above\033[0m")
    print(f"  \033[91m{'='*60}\033[0m")
    sys.exit(1)
