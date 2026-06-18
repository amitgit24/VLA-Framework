#!/usr/bin/env python3
"""Smoke test: KI training pipeline end-to-end.

Verifies the seven audited concerns in plans/check-the-data-loading-iridescent-teapot.md:
  1. Per-embodiment Cholesky stats present + finite for all three subtask datasets.
  2. delta_mu/sigma + fast_q01/q99 present + finite for all three datasets.
  3. KISubtaskDataset yields samples with the expected sequence layout
     (<|action_start|> at fast_token_start-1, FAST tokens in [start, start+len),
     <|im_end|> at start+len). Embodiment-id matches EMBODIMENT_ID_MAP.
  4. State binning runs through _state_to_str without silent fallback (loud raise
     if dataset_stats.json is missing 'state.p01/p99').
  5. subtask_annotation fallback rate is reported.
  6. Mask construction:  _build_fast_token_mask  +  build_joint_attn_mask
     produce  -inf  exactly on FAST + tail VLM columns and  0  on action-action
     columns (full bidirectional within the chunk).
  7. FlowMatchingActionExpert.compute_loss runs on a synthetic batch with the
     assembled mask and returns a finite scalar.

Sections that need real data on disk are SKIPPED (with a clear message) when the
dataset root is not provided or absent — so this can also run as a CI-style
mask/forward-only check.

Usage:
    # Mask + forward smoke only (no data needed):
    python tools/smoke_test_full_training_pipeline.py

    # Full pipeline (requires SUBTASK_DATA_ROOT and processor):
    python tools/smoke_test_full_training_pipeline.py \
        --subtask_root  /path/to/Dataset_Subtask \
        --model_path    ./qwen_checkpoint/checkpoint-30000 \
        --datasets      RoboTwin,Cobot_magic_dataset,Split_aloha_dataset \
        --samples_per_dataset 4
"""

import argparse
import os
import sys
import traceback

import numpy as np
import torch

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "src"))


# ── helpers ─────────────────────────────────────────────────────────────────

class Section:
    def __init__(self, name):
        self.name = name
        self.passed = 0
        self.failed = 0
        self.skipped = False
        self.skip_reason = ""

    def ok(self, msg):
        self.passed += 1
        print(f"  [OK]   {msg}")

    def fail(self, msg):
        self.failed += 1
        print(f"  [FAIL] {msg}")

    def skip(self, reason):
        self.skipped = True
        self.skip_reason = reason
        print(f"  [SKIP] {reason}")

    def header(self):
        print(f"\n=== {self.name} ===")


def assert_eq(sec: Section, label, got, want):
    if got == want:
        sec.ok(f"{label} == {want!r}")
    else:
        sec.fail(f"{label}: got {got!r}, expected {want!r}")


def assert_finite(sec: Section, label, arr):
    if np.all(np.isfinite(arr)):
        sec.ok(f"{label} all finite (shape={tuple(arr.shape)})")
    else:
        sec.fail(f"{label} contains NaN/Inf (shape={tuple(arr.shape)})")


# ── 1+2: stats files for all three datasets ─────────────────────────────────

def check_norm_stats(subtask_root, dataset_names, chunk_size, action_dim):
    sec = Section(f"norm_stats_delta for {dataset_names}")
    sec.header()
    if not subtask_root or not os.path.isdir(subtask_root):
        sec.skip(f"subtask_root not found: {subtask_root!r}")
        return sec

    for name in dataset_names:
        ddir = os.path.join(subtask_root, name, "norm_stats_delta")
        if not os.path.isdir(ddir):
            sec.fail(f"{name}: missing {ddir}")
            continue
        files = {
            "delta_mu.npy":                     (chunk_size, action_dim),
            "delta_sigma.npy":                  (chunk_size, action_dim),
            "action_correlation_cholesky.npy":  (chunk_size * action_dim,
                                                 chunk_size * action_dim),
            "fast_q01.npy":                     (action_dim,),
            "fast_q99.npy":                     (action_dim,),
        }
        for fname, want_shape in files.items():
            fp = os.path.join(ddir, fname)
            if not os.path.exists(fp):
                sec.fail(f"{name}/{fname}: missing")
                continue
            try:
                arr = np.load(fp)
            except Exception as e:
                sec.fail(f"{name}/{fname}: load error {e}")
                continue
            # delta_mu/sigma may have horizon >= chunk_size; allow that.
            if fname in ("delta_mu.npy", "delta_sigma.npy"):
                if arr.shape[0] < want_shape[0] or arr.shape[1] != want_shape[1]:
                    sec.fail(f"{name}/{fname}: shape {arr.shape} not >= {want_shape}")
                    continue
            elif arr.shape != want_shape:
                sec.fail(f"{name}/{fname}: shape {arr.shape} != {want_shape}")
                continue
            assert_finite(sec, f"{name}/{fname}", arr)
            if fname == "action_correlation_cholesky.npy":
                # Cholesky must be lower-triangular (within fp slop) and have
                # strictly positive diagonal.
                tri = np.triu(arr, k=1)
                if np.max(np.abs(tri)) > 1e-3:
                    sec.fail(f"{name}/cholesky: not lower-triangular "
                             f"(max upper |.| = {np.max(np.abs(tri)):.2e})")
                else:
                    sec.ok(f"{name}/cholesky lower-triangular")
                if np.min(np.diag(arr)) <= 0:
                    sec.fail(f"{name}/cholesky: non-positive diag entry")
                else:
                    sec.ok(f"{name}/cholesky positive diag "
                           f"(min={np.min(np.diag(arr)):.2e})")
    return sec


# ── 3+4+5: dataset sample shape + token positions ───────────────────────────

def check_dataset_samples(subtask_root, model_path, dataset_names,
                          samples_per_dataset, chunk_size,
                          embodiment_id_map):
    sec = Section("KISubtaskDataset sample assertions")
    sec.header()

    if not subtask_root or not os.path.isdir(subtask_root):
        sec.skip(f"subtask_root not found: {subtask_root!r}")
        return sec
    if not model_path or not os.path.isdir(model_path):
        sec.skip(f"model_path not found: {model_path!r}")
        return sec

    try:
        from transformers import AutoProcessor
        from src.fast_tokenizer import FastActionTokenizer
        from src.data.full_training_dataset import KISubtaskDataset
    except Exception as e:
        sec.skip(f"import failure: {e}")
        return sec

    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        # Register <|action_start|> at 151669 if absent (matches train_full_training.py).
        tok = processor.tokenizer
        if tok.convert_tokens_to_ids("<|action_start|>") is None:
            tok.add_special_tokens({"additional_special_tokens": ["<|action_start|>"]})
        fast_tok = FastActionTokenizer.load(os.path.join(PROJ, "src", "tokenizer"))
    except Exception as e:
        sec.skip(f"processor/fast tokenizer load failed: {e}")
        return sec

    action_start_id = tok.convert_tokens_to_ids("<|action_start|>")
    im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[-1]

    for name in dataset_names:
        root = os.path.join(subtask_root, name)
        if not os.path.isdir(root):
            sec.fail(f"{name}: missing {root}")
            continue
        emb_id = embodiment_id_map.get(name, 0)
        try:
            ds = KISubtaskDataset(
                root_dir=root,
                processor=processor,
                fast_tokenizer=fast_tok,
                shuffle=False,
                buffer_size=samples_per_dataset + 4,
                max_seq_length=2048,
                chunk_size=chunk_size,
                rank=0, world_size=1,
                split="train", val_ratio=0.0,
                media_type="image",
                use_image_augmentation=False,
                qwen_vocab_size=151936,
                embodiment_id=emb_id,
            )
        except Exception as e:
            sec.fail(f"{name}: __init__ failed: {e}")
            continue

        n_seen = 0
        n_subtask_fallback = 0
        try:
            it = iter(ds)
            while n_seen < samples_per_dataset:
                sample = next(it)
                if sample is None:
                    continue
                n_seen += 1
                ids = sample["input_ids"]
                fs = int(sample["fast_token_start"])
                fl = int(sample["fast_token_len"])
                tgt = sample["action_trajectory"]
                cs = sample["current_state"]

                # Shapes
                if tgt is None or tgt.shape != (chunk_size, 14):
                    sec.fail(f"{name} sample {n_seen}: action_trajectory "
                             f"shape {None if tgt is None else tuple(tgt.shape)}")
                else:
                    if torch.isfinite(tgt).all() and tgt.abs().max() < 20.0:
                        sec.ok(f"{name} sample {n_seen}: target finite, "
                               f"|z|max={tgt.abs().max():.2f}")
                    else:
                        sec.fail(f"{name} sample {n_seen}: target non-finite "
                                 f"or |z|>20 (max={tgt.abs().max():.2f})")
                if cs is None or cs.shape != (14,):
                    sec.fail(f"{name} sample {n_seen}: current_state shape bad")

                # Token positions
                if fl <= 0:
                    sec.fail(f"{name} sample {n_seen}: fast_token_len={fl}")
                if fs < 1 or fs + fl > ids.size(0):
                    sec.fail(f"{name} sample {n_seen}: bad fs/fl "
                             f"({fs}, {fl}, seq_len={ids.size(0)})")
                else:
                    if int(ids[fs - 1].item()) == action_start_id:
                        sec.ok(f"{name} sample {n_seen}: <|action_start|> at fs-1")
                    else:
                        sec.fail(f"{name} sample {n_seen}: token at fs-1 is "
                                 f"{int(ids[fs - 1].item())}, expected "
                                 f"action_start_id={action_start_id}")
                    if int(ids[fs + fl].item()) == im_end_id:
                        sec.ok(f"{name} sample {n_seen}: <|im_end|> at fs+fl")
                    else:
                        sec.fail(f"{name} sample {n_seen}: token at fs+fl is "
                                 f"{int(ids[fs + fl].item())}, expected "
                                 f"im_end_id={im_end_id}")

                # Embodiment id
                if int(sample.get("embodiment_id", -1)) != emb_id:
                    sec.fail(f"{name} sample {n_seen}: embodiment_id "
                             f"{sample.get('embodiment_id')} != {emb_id}")

                # Subtask fallback detection: decode the assistant span to look
                # for the literal default string.
                txt = tok.decode(ids[:fs - 1], skip_special_tokens=False)
                if "Execute the subtask." in txt:
                    n_subtask_fallback += 1
        except StopIteration:
            sec.fail(f"{name}: only {n_seen}/{samples_per_dataset} samples drawn")
        except RuntimeError as e:
            # _state_to_str / _normalize tightening — surface clearly.
            sec.fail(f"{name}: hard error during iteration: {e}")
        except Exception as e:
            sec.fail(f"{name}: unexpected error: {e}\n{traceback.format_exc()}")

        if n_seen > 0:
            print(f"  [INFO] {name}: subtask_annotation fallback rate "
                  f"{n_subtask_fallback}/{n_seen}")
            if n_subtask_fallback == n_seen:
                sec.fail(f"{name}: ALL samples used the fallback subtask string "
                         f"— check parquet 'subtask_annotation' column.")
    return sec


# ── 6: mask construction (no data, no model needed) ─────────────────────────

def check_mask_construction(chunk_size, action_dim):
    sec = Section("Attention mask: fast-token + joint-attn")
    sec.header()
    try:
        from src.train_full_training import _build_fast_token_mask
        from src.action_expert import build_joint_attn_mask
    except Exception as e:
        sec.fail(f"import failed: {e}")
        return sec

    B = 3
    prefix_len = 32
    # Sample 0: FAST at [10..15) (len=5), tail = pos 15..31
    # Sample 1: no FAST  (fl=0)
    # Sample 2: FAST at [20..30) (len=10), tail = pos 30..31
    fs = torch.tensor([10,  0, 20], dtype=torch.long)
    fl = torch.tensor([5,   0, 10], dtype=torch.long)
    attn_mask = torch.ones(B, prefix_len, dtype=torch.long)
    # Pad last 4 positions of sample 1 to test pad-OR-fast union.
    attn_mask[1, -4:] = 0

    fast_mask = _build_fast_token_mask(fs, fl, prefix_len, device=torch.device("cpu"))
    assert_eq(sec, "fast_mask shape", tuple(fast_mask.shape), (B, prefix_len))
    # Sample 0: True for pos >= 10
    if bool(fast_mask[0, 9].item()) is False and bool(fast_mask[0, 10].item()) is True \
            and bool(fast_mask[0, prefix_len - 1].item()) is True:
        sec.ok("sample 0: True iff pos >= fs (with fl>0)")
    else:
        sec.fail(f"sample 0 boundary wrong: row={fast_mask[0].tolist()}")
    # Sample 1: fl==0 → all False everywhere
    if not bool(fast_mask[1].any().item()):
        sec.ok("sample 1: fl=0 → all False")
    else:
        sec.fail(f"sample 1 should be all False: {fast_mask[1].tolist()}")

    vlm_pad = (attn_mask == 0)
    joint = build_joint_attn_mask(
        batch=B, prefix_len=prefix_len, chunk=chunk_size,
        device=torch.device("cpu"), dtype=torch.float32,
        vlm_key_padding_mask=vlm_pad, fast_token_mask=fast_mask,
    )
    assert_eq(sec, "joint_mask shape",
              tuple(joint.shape), (B, 1, chunk_size, prefix_len + chunk_size))

    neg_inf = torch.finfo(torch.float32).min

    # Action-action region (last `chunk` cols): must be all 0 → full bidirectional.
    aa = joint[..., prefix_len:]
    if torch.all(aa == 0):
        sec.ok("action-action cols are 0 (full bidirectional within chunk)")
    else:
        sec.fail(f"action-action cols not all 0 (max={aa.max().item()}, "
                 f"min={aa.min().item()})")

    # Sample 0: cols 10..prefix_len-1 must be neg_inf for ALL action queries.
    s0 = joint[0, 0]  # [chunk, prefix_len + chunk]
    if torch.all(s0[:, 10:prefix_len] == neg_inf):
        sec.ok("sample 0: FAST + tail VLM cols are -inf")
    else:
        sec.fail("sample 0: FAST/tail not all masked")
    if torch.all(s0[:, :10] == 0):
        sec.ok("sample 0: prefix cols [0..fs) are 0")
    else:
        sec.fail("sample 0: pre-FAST prefix cols not all 0")

    # Sample 1: fl=0 → only padding (last 4 prefix cols) is masked.
    s1 = joint[1, 0]
    if torch.all(s1[:, prefix_len - 4:prefix_len] == neg_inf):
        sec.ok("sample 1: pad cols are -inf")
    else:
        sec.fail("sample 1: pad cols not all -inf")
    if torch.all(s1[:, :prefix_len - 4] == 0):
        sec.ok("sample 1: non-pad prefix cols are 0")
    else:
        sec.fail("sample 1: non-pad cols not all 0")
    return sec


# ── 7: FlowMatchingActionExpert forward + compute_loss on synthetic batch ───

def check_action_expert_forward(chunk_size, action_dim, num_layers):
    sec = Section("FlowMatchingActionExpert.compute_loss (synthetic)")
    sec.header()
    try:
        from src.action_expert import FlowMatchingActionExpert
    except Exception as e:
        sec.fail(f"import failed: {e}")
        return sec

    torch.manual_seed(0)
    B = 2
    prefix_len = 16
    # Use a SMALL expert for speed; head/kv geometry must match B1K parity.
    model = FlowMatchingActionExpert(
        action_dim=action_dim,
        chunk_size=chunk_size,
        num_layers=2,           # tiny for smoke
        hidden_dim=768,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        mlp_dim=2304,
    ).to(torch.float32).eval()

    H_kv, D = 8, 128
    # mixed_K/V: [num_expert_layers, B, prefix_len, kv_heads*head_dim]
    mixed_k = torch.randn(2, B, prefix_len, H_kv * D)
    mixed_v = torch.randn(2, B, prefix_len, H_kv * D)
    cos_act = torch.randn(B, chunk_size, D)
    sin_act = torch.randn(B, chunk_size, D)
    actions = torch.randn(B, chunk_size, action_dim) * 0.5
    attn_mask = torch.ones(B, prefix_len, dtype=torch.long)
    fs = torch.tensor([8, 12], dtype=torch.long)
    fl = torch.tensor([4, 4], dtype=torch.long)

    try:
        from src.train_full_training import _build_fast_token_mask
    except Exception as e:
        sec.fail(f"_build_fast_token_mask import: {e}")
        return sec
    fast_mask = _build_fast_token_mask(fs, fl, prefix_len, device=torch.device("cpu"))

    try:
        with torch.no_grad():
            loss = model.compute_loss(
                actions=actions,
                mixed_cond=(mixed_k, mixed_v),
                cos_act=cos_act, sin_act=sin_act,
                num_samples=1,
                attention_mask=attn_mask,
                fast_token_mask=fast_mask,
                embodiment_id=None,    # falls back to identity noise
            )
        if torch.isfinite(loss):
            sec.ok(f"compute_loss finite: {loss.item():.4f}")
        else:
            sec.fail(f"compute_loss non-finite: {loss.item()}")
    except Exception as e:
        sec.fail(f"compute_loss raised: {e}\n{traceback.format_exc()}")
    return sec


# ── main ────────────────────────────────────────────────────────────────────

def parse_emb_map(spec):
    out = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            out[k.strip()] = int(v.strip())
        except ValueError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subtask_root",
                    default=os.environ.get("SUBTASK_DATA_ROOT", ""))
    ap.add_argument("--model_path", default="")
    ap.add_argument(
        "--datasets",
        default="RoboTwin,Cobot_magic_dataset,Split_aloha_dataset",
    )
    ap.add_argument("--samples_per_dataset", type=int, default=4)
    ap.add_argument("--chunk_size", type=int, default=30)
    ap.add_argument("--action_dim", type=int, default=14)
    ap.add_argument("--num_expert_layers", type=int, default=28)
    ap.add_argument(
        "--embodiment_id_map",
        default=os.environ.get(
            "EMBODIMENT_ID_MAP",
            "RoboTwin=0,Cobot_magic_dataset=1,Split_aloha_dataset=2",
        ),
    )
    args = ap.parse_args()

    dataset_names = [n.strip() for n in args.datasets.split(",") if n.strip()]
    emb_map = parse_emb_map(args.embodiment_id_map)

    sections = []

    sections.append(check_norm_stats(
        args.subtask_root, dataset_names, args.chunk_size, args.action_dim,
    ))
    sections.append(check_dataset_samples(
        args.subtask_root, args.model_path, dataset_names,
        args.samples_per_dataset, args.chunk_size, emb_map,
    ))
    sections.append(check_mask_construction(args.chunk_size, args.action_dim))
    sections.append(check_action_expert_forward(
        args.chunk_size, args.action_dim, args.num_expert_layers,
    ))

    print("\n=== SUMMARY ===")
    total_pass = total_fail = 0
    for sec in sections:
        status = "SKIPPED" if sec.skipped else f"{sec.passed}P/{sec.failed}F"
        extra = f"  ({sec.skip_reason})" if sec.skipped else ""
        print(f"  {sec.name:60s} {status}{extra}")
        if not sec.skipped:
            total_pass += sec.passed
            total_fail += sec.failed
    print(f"\nTOTAL: {total_pass} passed, {total_fail} failed")
    sys.exit(1 if total_fail else 0)


if __name__ == "__main__":
    main()
