#!/usr/bin/env python3
"""
QWEN Pretrain Inference — Type 4: VLM Free-Form Query
======================================================
PURPOSE
-------
Use the QWEN pretrain checkpoint purely as a vision-language model — ask it
any free-form question about a robot scene image and get a plain text answer.
No action token decoding involved.

This answers: "Did the model retain general VLM capability after 30k steps of
robot action pretraining, or has it catastrophically forgotten how to describe
images / answer questions?"

If the model answers coherently, VLM capability is preserved.
If it outputs action tokens or nonsense, something went wrong during training.

WHAT IT SHOWS
-------------
  - The image fed to the model (optionally saved to disk)
  - The question asked
  - The model's text response (plain English)
  - A rough "VLM health" indicator: was the response meaningful text, or did
    the model accidentally output action tokens instead?

WHEN TO USE
-----------
  - Regression check after every major pretraining run
  - Comparing a fresh base model vs a pretrained checkpoint to see if VLM
    quality degraded
  - Quick demo: show the model a robot scene and ask "What task is being performed?"

HOW TO RUN
----------
  # Ask a question about a user-provided image
  python inference/qwen_analysis/inference_vlm_query.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --image /path/to/robot_frame.jpg \
      --question "What is the robot arm doing in this image?"

  # Pull a random frame from a dataset and ask a question
  python inference/qwen_analysis/inference_vlm_query.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --question "Describe what you see."

  # Compare base model vs trained checkpoint side by side
  python inference/qwen_analysis/inference_vlm_query.py \
      --checkpoint checkpoints/QWEN_pretraining_checkpoint/checkpoint-30000 \
      --base_model archive/QWEN_Pretraining_Final_Copy/Qwen3-VL-2B-Instruct \
      --dataset_root /mnt/.../Dataset_QWen_actionexpert/Robotwin \
      --question "What object is on the table?"

OUTPUT
------
  ============================================================
  IMAGE : /path/to/frame.jpg
  QUESTION : "What is the robot arm doing?"
  ─────────────────────────────────────────────────────────────
  BASE MODEL ANSWER:
    "The robotic arm is picking up a small red block from the
     surface and moving it towards the left side of the table."

  TRAINED MODEL ANSWER:
    "The robot is manipulating a cube-shaped object..."

  VLM HEALTH : OK (text response, no action tokens detected)
  ============================================================

NOTES
-----
  - max_new_tokens is set to 256 for free-form text (vs 128 for action inference).
  - The VLM health check looks for high-ID token patterns that indicate the
    model accidentally generated action tokens instead of text.
  - If --base_model is not provided, only the trained checkpoint is queried.
  - Images are resized to fit within Qwen's max pixel budget automatically.
"""

import argparse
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
    from decord import VideoReader, cpu as decord_cpu
    _DECORD = True
except ImportError:
    _DECORD = False

CAMERAS = [
    "observation.images.cam_high",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model(checkpoint_path: str, device: str):
    print(f"  Loading: {checkpoint_path}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(checkpoint_path, trust_remote_code=True)
    return model, processor


def _detect_action_tokens(out_ids, mapping_anchor: int) -> int:
    """Count how many output tokens fall in the action token ID range."""
    count = 0
    for tok in out_ids:
        fid = mapping_anchor - tok.item()
        if 0 <= fid < 8192:
            count += 1
    return count


def _load_random_frame(dataset_root: str, split: str = "val", val_ratio: float = 0.15):
    """Load a random frame + images from dataset_root."""
    import glob
    import pandas as pd

    files = sorted(glob.glob(
        os.path.join(dataset_root, "data", "**", "*.parquet"), recursive=True
    ))
    if split in ("train", "val"):
        files = [f for f in files
                 if (zlib.adler32(os.path.basename(f).encode()) % 100 < int(val_ratio * 100))
                 == (split == "val")]
    if not files:
        raise FileNotFoundError(f"No parquet files in {dataset_root}")

    fp    = random.choice(files)
    df    = pd.read_parquet(fp)
    idx   = random.randint(0, max(0, len(df) - 16))
    row   = df.iloc[idx]
    fname = os.path.basename(fp)
    chunk = os.path.basename(os.path.dirname(fp))
    ep_str = fname.split("_")[1].split(".")[0] if "_" in fname else "00000"

    images = []
    if _DECORD:
        vid_root = os.path.join(dataset_root, "videos")
        for cam in CAMERAS:
            vp = os.path.join(vid_root, cam, chunk, f"episode_{ep_str}.mp4")
            if os.path.exists(vp):
                try:
                    vr  = VideoReader(vp, ctx=decord_cpu(0))
                    arr = vr[min(idx, len(vr)-1)].asnumpy()[:, :, ::-1].copy()
                    images.append(Image.fromarray(arr))
                except Exception:
                    pass

    instruction = row.get("instruction", "")
    if isinstance(instruction, (list, np.ndarray)):
        instruction = str(instruction[0]) if len(instruction) else ""
    return images, str(instruction), f"{chunk}/{fname} frame {idx}"


def _query(model, processor, images: list, question: str, device: str,
           max_new_tokens: int = 256) -> tuple:
    """Run a free-form VLM query. Returns (text_response, action_token_count)."""
    content = [{"type": "image", "image": img} for img in images]
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]

    text_in = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text_in],
        images=images if images else None,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    with torch.no_grad():
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )

    prompt_len    = inputs["input_ids"].shape[1]
    out_ids       = gen[0][prompt_len:]
    text_response = processor.decode(out_ids, skip_special_tokens=True)

    mapping_anchor = len(processor.tokenizer) - 1 - 200
    n_action_toks  = _detect_action_tokens(out_ids, mapping_anchor)

    return text_response, n_action_toks, len(out_ids)


def _vlm_health(n_action_toks: int, n_total: int) -> str:
    if n_total == 0:
        return "EMPTY — model produced nothing"
    ratio = n_action_toks / n_total
    if ratio > 0.5:
        return f"UNHEALTHY ⚠  ({ratio*100:.0f}% action tokens in response — model forgot VLM mode)"
    elif ratio > 0.1:
        return f"DEGRADED  ({ratio*100:.0f}% action tokens mixed into text)"
    else:
        return "OK  (text response, no significant action token contamination)"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_vlm_query(
    trained_ckpt: str,
    question: str,
    images: list,
    source_label: str,
    base_model: str | None = None,
    save_images: bool = False,
    out_dir: str = "vlm_query_output",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nSource : {source_label}")
    print(f"Question: {question}")

    if save_images and images:
        os.makedirs(out_dir, exist_ok=True)
        for i, img in enumerate(images):
            p = os.path.join(out_dir, f"query_cam{i}.jpg")
            img.save(p)
            print(f"  Saved image: {p}")

    # ── Load and query base model (optional) ──────────────────────────────
    base_response = base_health = None
    if base_model:
        print(f"\nLoading BASE model ...")
        m_base, p_base = _load_model(base_model, device)
        base_response, base_act, base_n = _query(m_base, p_base, images, question, device)
        base_health = _vlm_health(base_act, base_n)
        del m_base  # free VRAM before loading trained model

    # ── Load and query trained checkpoint ─────────────────────────────────
    print(f"\nLoading TRAINED checkpoint ...")
    m_train, p_train = _load_model(trained_ckpt, device)
    train_response, train_act, train_n = _query(m_train, p_train, images, question, device)
    train_health = _vlm_health(train_act, train_n)

    # ── Print report ──────────────────────────────────────────────────────
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"VLM FREE-FORM QUERY")
    print(f"  Source  : {source_label}")
    print(f"  Images  : {len(images)}")
    print(f"  Question: {question}")
    print("-" * 62)

    if base_response is not None:
        print(f"BASE MODEL ANSWER:")
        print(f"  {base_response}")
        print(f"  VLM Health: {base_health}")
        print("-" * 62)

    print(f"TRAINED MODEL ANSWER:")
    print(f"  {train_response}")
    print(f"  VLM Health: {train_health}")
    print(sep + "\n")

    return {
        "question":       question,
        "base_response":  base_response,
        "train_response": train_response,
        "train_health":   train_health,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="QWEN pretrain VLM free-form query — regression check for language capability."
    )
    p.add_argument("--checkpoint",    required=True,  help="Trained checkpoint path")
    p.add_argument("--base_model",    default=None,
                   help="Optional base (untrained) model path for side-by-side comparison")

    # Image source: either provide a file directly, or auto-load from a dataset
    img_src = p.add_mutually_exclusive_group(required=True)
    img_src.add_argument("--image",        help="Path to an image file (.jpg/.png)")
    img_src.add_argument("--dataset_root", help="Dataset root; a random frame will be used")

    p.add_argument("--question",  required=True,   help='Free-form question, e.g. "What is the robot doing?"')
    p.add_argument("--split",     default="val",   choices=["train", "val", "all"])
    p.add_argument("--val_ratio", default=0.15,    type=float)
    p.add_argument("--save_images", action="store_true")
    p.add_argument("--out_dir",   default="vlm_query_output")
    args = p.parse_args()

    # Resolve images
    if args.image:
        images       = [Image.open(args.image).convert("RGB")]
        source_label = args.image
    else:
        images, inst, source_label = _load_random_frame(
            args.dataset_root, args.split, args.val_ratio
        )
        print(f"Auto-loaded: {source_label}")
        print(f"Episode instruction: {inst}")

    run_vlm_query(
        trained_ckpt=args.checkpoint,
        question=args.question,
        images=images,
        source_label=source_label,
        base_model=args.base_model,
        save_images=args.save_images,
        out_dir=args.out_dir,
    )
