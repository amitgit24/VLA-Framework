#!/usr/bin/env python3
"""
QWEN Pretrain Inference — Type 3: Episode Rollout (Temporal Consistency)
=========================================================================
PURPOSE
-------
Walk through every frame of a single robot episode and run the QWEN model
at each timestep.  Collects the full predicted action trajectory and checks
whether the predictions are temporally consistent — i.e., does the model keep
predicting sensible robot actions across 100+ consecutive frames, or does it
start outputting garbage/text at some point?

This answers: "Is the model stable over a full episode, or does it drift?"

WHAT IT SHOWS
-------------
  - Per-timestep predicted action chunk  [chunk_size=16, 14]
  - "Drift detection": flags frames where the model stops predicting action
    tokens and produces plain text instead (a sign of training instability)
  - Optional comparison against ground truth at each step
  - Saves the full predicted trajectory as a .npy file so you can plot it

WHEN TO USE
-----------
  - After pretraining, to verify the model handles full episodes (not just
    isolated frames)
  - When debugging a new dataset to see if action predictions collapse at
    certain episode lengths
  - Before handing a checkpoint off to KI training — if rollout drifts badly
    here, KI training will also struggle

HOW TO RUN
----------
  # Run full rollout on a specific episode file
  python inference/qwen_analysis/inference_episode_rollout.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --episode_parquet /mnt/.../data/chunk_00/episode_00123.parquet \
      --out_dir rollout_output/

  # Pick a random episode from the val split
  python inference/qwen_analysis/inference_episode_rollout.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --split val

OUTPUT
------
  rollout_output/
    predictions.npy        — float32 [num_frames, chunk_size, 14]  predicted actions
    ground_truth.npy       — float32 [num_frames, chunk_size, 14]  GT actions
    drift_report.csv       — per-frame: frame_idx, action_tokens, drift_flag
    summary.txt            — overall metrics (drift rate, mean MSE)

  Console:
    Frame 000/240 | tokens: 48 | drift: NO  | step_mse: 0.0031
    Frame 001/240 | tokens: 48 | drift: NO  | step_mse: 0.0028
    ...
    Frame 187/240 | tokens:  3 | drift: YES | (model produced text)

NOTES
-----
  - Processing a full 240-frame episode takes ~2-4 minutes on one GPU.
  - RoboTwin video frames have R↔B channels swapped; corrected automatically.
  - chunk_size=16 is fixed to match pretrain training convention.
  - Frames where no images exist (missing video file) are skipped; logged.
"""

import argparse
import csv
import json
import os
import random
import sys
import zlib

import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:
    from tokenizer.action_processor import UniversalActionProcessor
    _ACTION_PROC_AVAILABLE = True
except ImportError:
    _ACTION_PROC_AVAILABLE = False

try:
    from decord import VideoReader, cpu as decord_cpu
    _DECORD = True
except ImportError:
    _DECORD = False
    print("[WARN] decord not available — image loading will be skipped.")

# ---------------------------------------------------------------------------
CHUNK_SIZE = 16
CAMERAS = [
    "observation.images.cam_high",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_stats(dataset_root: str) -> dict:
    path = os.path.join(dataset_root, "dataset_stats.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _encode_state(state: np.ndarray, stats: dict, dataset_name: str) -> str:
    ds_stats = stats.get(dataset_name, stats)
    s_stats  = ds_stats.get("state", {})
    if s_stats:
        p01   = np.array(s_stats["p01"], dtype=np.float32)
        p99   = np.array(s_stats["p99"], dtype=np.float32)
        denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
        normed = np.clip(2.0 * (state - p01) / denom - 1.0, -1.0, 1.0)
    else:
        normed = np.clip(state, -1.0, 1.0)
    bins = np.round((normed + 1.0) / 2.0 * 255).astype(int)
    return " ".join(map(str, bins.tolist()))


def _normalize_action(chunk: np.ndarray, stats: dict, dataset_name: str) -> np.ndarray:
    ds_stats = stats.get(dataset_name, stats)
    a_stats  = ds_stats.get("action", {})
    if not a_stats:
        return chunk
    p01   = np.array(a_stats["p01"], dtype=np.float32)
    p99   = np.array(a_stats["p99"], dtype=np.float32)
    denom = np.where(p99 - p01 == 0, 1.0, p99 - p01)
    return np.clip(2.0 * (chunk - p01) / denom - 1.0, -1.0, 1.0)


def _open_video_readers(dataset_root: str, chunk: str, ep_str: str) -> dict:
    """Open one VideoReader per camera; return {cam_name: VideoReader}."""
    readers = {}
    if not _DECORD:
        return readers
    vid_root = os.path.join(dataset_root, "videos")
    for cam in CAMERAS:
        vp = os.path.join(vid_root, cam, chunk, f"episode_{ep_str}.mp4")
        if os.path.exists(vp):
            try:
                readers[cam] = VideoReader(vp, ctx=decord_cpu(0))
            except Exception:
                pass
    return readers


def _get_frame(readers: dict, frame_idx: int) -> list:
    images = []
    for cam in CAMERAS:
        vr = readers.get(cam)
        if vr is None:
            continue
        fidx = min(frame_idx, len(vr) - 1)
        try:
            arr = vr[fidx].asnumpy()[:, :, ::-1].copy()  # BGR→RGB
            images.append(Image.fromarray(arr))
        except Exception:
            pass
    return images


def _decode_tokens(out_ids, mapping_anchor: int, action_processor) -> tuple:
    fast_ids = []
    for tok in out_ids:
        fid = mapping_anchor - tok.item()
        if 0 <= fid < 8192:
            fast_ids.append(fid)
        elif fast_ids:
            break
    decoded = None
    if fast_ids and action_processor:
        try:
            decoded = action_processor.decode(
                [fast_ids], time_horizon=CHUNK_SIZE, action_dim=14
            )
        except Exception:
            pass
    return fast_ids, decoded


def _pick_random_episode(dataset_root: str, split: str, val_ratio: float):
    import glob
    files = sorted(glob.glob(
        os.path.join(dataset_root, "data", "**", "*.parquet"), recursive=True
    ))
    if split in ("train", "val"):
        files = [f for f in files
                 if (zlib.adler32(os.path.basename(f).encode()) % 100 < int(val_ratio * 100))
                 == (split == "val")]
    if not files:
        raise FileNotFoundError(f"No parquet files for split='{split}' in {dataset_root}")
    return random.choice(files)


# ---------------------------------------------------------------------------
# Main rollout
# ---------------------------------------------------------------------------

class QwenEpisodeRollout:
    def __init__(self, checkpoint_path: str, tokenizer_path: str | None = None):
        print(f"Loading model from {checkpoint_path} ...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            checkpoint_path, trust_remote_code=True
        )
        self.mapping_anchor = len(self.processor.tokenizer) - 1 - 200

        self.action_processor = None
        if _ACTION_PROC_AVAILABLE:
            tok = tokenizer_path or os.path.join(_SRC, "tokenizer")
            try:
                self.action_processor = UniversalActionProcessor.from_pretrained(tok)
            except Exception:
                pass

    def run(self, episode_parquet: str, dataset_root: str,
            out_dir: str = "rollout_output", step: int = 1):
        import pandas as pd

        dataset_name = os.path.basename(dataset_root.rstrip("/"))
        stats        = _load_stats(dataset_root)

        # Resolve chunk + episode string from file path
        fname   = os.path.basename(episode_parquet)
        chunk   = os.path.basename(os.path.dirname(episode_parquet))
        ep_str  = fname.split("_")[1].split(".")[0] if "_" in fname else "00000"

        df = pd.read_parquet(episode_parquet)
        print(f"\nEpisode: {chunk}/{fname}  ({len(df)} frames)")

        readers = _open_video_readers(dataset_root, chunk, ep_str)
        print(f"Cameras open: {list(readers.keys()) or '(none — check video path)'}")

        os.makedirs(out_dir, exist_ok=True)

        predictions  = []   # [T, CHUNK_SIZE, 14]
        ground_truth = []   # [T, CHUNK_SIZE, 14]
        drift_log    = []   # list of dicts per frame

        total = len(df)
        for frame_idx in range(0, total - CHUNK_SIZE, step):
            row       = df.iloc[frame_idx]
            images    = _get_frame(readers, frame_idx)

            # State
            raw_state = row.get("observation.state", row.get("state", None))
            state_str = ""
            if raw_state is not None:
                state_str = _encode_state(np.array(raw_state, dtype=np.float32), stats, dataset_name)

            # Instruction
            instruction = "Do the task."
            for col in ("instruction", "language_annotation"):
                v = row.get(col)
                if v is not None:
                    instruction = str(v[0] if isinstance(v, (list, np.ndarray)) else v)
                    break

            # GT action chunk
            gt_rows = df.iloc[frame_idx: frame_idx + CHUNK_SIZE]
            gt_acts = []
            for _, r in gt_rows.iterrows():
                a = r.get("action", r.get("actions", None))
                gt_acts.append(np.array(a, dtype=np.float32) if a is not None else np.zeros(14))
            while len(gt_acts) < CHUNK_SIZE:
                gt_acts.append(gt_acts[-1])
            gt_chunk = np.array(gt_acts)

            # Build prompt
            prompt  = f"{instruction} state : {state_str} [Robot action]"
            content = [{"type": "image", "image": img} for img in images]
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]

            text_in = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text_in], images=images if images else None, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            with torch.no_grad():
                gen = self.model.generate(
                    **inputs, max_new_tokens=128,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                )

            prompt_len    = inputs["input_ids"].shape[1]
            out_ids       = gen[0][prompt_len:]
            fast_ids, dec = _decode_tokens(out_ids, self.mapping_anchor, self.action_processor)

            is_drift = len(fast_ids) < 4  # fewer than 4 action tokens = likely plain text

            # MSE against GT if decoding succeeded
            step_mse = None
            pred_arr = None
            if dec is not None:
                pred_arr = np.array(dec).reshape(CHUNK_SIZE, -1)
                if pred_arr.shape == gt_chunk.shape:
                    step_mse = float(np.mean((pred_arr - gt_chunk) ** 2))

            predictions.append(pred_arr if pred_arr is not None else np.zeros((CHUNK_SIZE, 14)))
            ground_truth.append(gt_chunk)
            drift_log.append({
                "frame_idx":    frame_idx,
                "action_tokens": len(fast_ids),
                "drift":         is_drift,
                "step_mse":      step_mse,
            })

            # Console progress
            drift_str = "YES ⚠" if is_drift else "NO "
            mse_str   = f"step_mse: {step_mse:.4f}" if step_mse is not None else "no decode"
            print(f"  Frame {frame_idx:03d}/{total} | tokens: {len(fast_ids):3d} "
                  f"| drift: {drift_str} | {mse_str}")

        # ── Save outputs ──────────────────────────────────────────────────
        pred_arr = np.array(predictions, dtype=np.float32)
        gt_arr   = np.array(ground_truth, dtype=np.float32)
        np.save(os.path.join(out_dir, "predictions.npy"),  pred_arr)
        np.save(os.path.join(out_dir, "ground_truth.npy"), gt_arr)

        csv_path = os.path.join(out_dir, "drift_report.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["frame_idx", "action_tokens", "drift", "step_mse"])
            w.writeheader()
            w.writerows(drift_log)

        n_drift   = sum(r["drift"] for r in drift_log)
        valid_mse = [r["step_mse"] for r in drift_log if r["step_mse"] is not None]
        mean_mse  = np.mean(valid_mse) if valid_mse else None
        drift_pct = n_drift / max(len(drift_log), 1) * 100

        summary = (
            f"Episode   : {chunk}/{fname}\n"
            f"Frames    : {len(drift_log)}\n"
            f"Drift rate: {drift_pct:.1f}% ({n_drift} / {len(drift_log)} frames)\n"
            f"Mean MSE  : {mean_mse:.6f}\n" if mean_mse else f"Mean MSE  : N/A\n"
        )
        with open(os.path.join(out_dir, "summary.txt"), "w") as f:
            f.write(summary)

        print(f"\n{'=' * 54}")
        print("ROLLOUT SUMMARY")
        print(summary)
        print(f"Saved to: {out_dir}/")
        print(f"{'=' * 54}\n")

        return {"drift_rate": drift_pct, "mean_mse": mean_mse, "n_frames": len(drift_log)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="QWEN pretrain episode rollout inference.")
    p.add_argument("--checkpoint",       required=True)
    p.add_argument("--dataset_root",     required=True,
                   help="Dataset root with data/ and videos/ subdirectories")
    p.add_argument("--episode_parquet",  default=None,
                   help="Path to a specific .parquet file. If omitted, one is chosen randomly.")
    p.add_argument("--split",            default="val", choices=["train", "val", "all"])
    p.add_argument("--val_ratio",        default=0.15, type=float)
    p.add_argument("--step",             default=1, type=int,
                   help="Run inference every N frames (1 = every frame, 4 = every 4th)")
    p.add_argument("--out_dir",          default="rollout_output")
    p.add_argument("--tokenizer_path",   default=None)
    args = p.parse_args()

    ep_parquet = args.episode_parquet
    if ep_parquet is None:
        ep_parquet = _pick_random_episode(args.dataset_root, args.split, args.val_ratio)
        print(f"Auto-selected: {ep_parquet}")

    rollout = QwenEpisodeRollout(args.checkpoint, args.tokenizer_path)
    rollout.run(
        episode_parquet=ep_parquet,
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
        step=args.step,
    )
