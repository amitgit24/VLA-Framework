#!/usr/bin/env python3
"""
Smoke test: KI Web DataLoader
==============================
Exercises the full web data loading pipeline end-to-end:
  1.  Shard discovery   – find_tar_shards() finds shards for each child
  2.  Tar iteration     – iter_tar_grouped_samples() yields valid dicts
  3.  Payload extract   – extract_sample_payload() returns image bytes + json
  4.  Image decode      – load_image_from_bytes() returns non-null, non-black PIL image
  5.  Conversation      – build_web_conversation() returns valid conversation list
  6.  KIWebDataset      – dataset yields samples with correct keys/shapes
  7.  ki_collate_fn     – collation produces correct batch tensor shapes
  8.  DataLoader iter   – torch DataLoader drives the pipeline without error

Run from the project root:
    python tools/smoke_test_full_training_web_dataloader.py
Or point at a different model / web root:
    python tools/smoke_test_full_training_web_dataloader.py \
        --model_path ./qwen_checkpoint/checkpoint-30000 \
        --web_root /data/post_training/Full_training_dataset/Dataset_web \
        --samples_per_child 5 --batch_size 2
"""

import argparse
import os
import sys
import random
import traceback

import numpy as np

# ── path setup ───────────────────────────────────────────────────────────────
# full_training_dataset.py uses `from src.fast_tokenizer import ...` so the PROJECT ROOT
# must be on sys.path (not src/). The smoke test imports via the src.* prefix too.
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "src"))  # also allow bare `data.*` imports

# ── imports ──────────────────────────────────────────────────────────────────
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from src.data.full_training_dataset import KIWebDataset, ki_collate_fn
from src.data._web_helpers import (
    WEB_CHILD_WEIGHTS,
    build_web_conversation,
    extract_sample_payload,
    find_tar_shards,
    iter_tar_grouped_samples,
    load_image_from_bytes,
)
from src.fast_tokenizer import FastActionTokenizer

# ── helpers ──────────────────────────────────────────────────────────────────
PASS = "\033[92m  ✅ PASS\033[0m"
FAIL = "\033[91m  ❌ FAIL\033[0m"
WARN = "\033[93m  ⚠️  WARN\033[0m"

results = []

def check(name: str, ok: bool, detail: str = ""):
    tag = PASS if ok else FAIL
    line = f"{tag}  {name}"
    if detail:
        line += f"  →  {detail}"
    print(line)
    results.append((name, ok, detail))
    return ok


def section(title: str):
    print(f"\n{'─'*64}")
    print(f"  {title}")
    print(f"{'─'*64}")


def is_black(img: Image.Image, thresh: float = 0.99) -> bool:
    arr = np.array(img.convert("RGB"))
    return float((arr == 0).all(axis=-1).mean()) >= thresh


# ── test stages ──────────────────────────────────────────────────────────────

def test_shard_discovery(web_root: str):
    section("Stage 1 — Shard discovery (find_tar_shards)")
    expected_children = list(WEB_CHILD_WEIGHTS.keys())
    found_children = []
    child_shards = {}

    for name in sorted(os.listdir(web_root)):
        child = os.path.join(web_root, name)
        if not os.path.isdir(child):
            continue
        shards = find_tar_shards(child)
        child_shards[name] = shards
        check(f"  {name}: {len(shards)} shards found", len(shards) > 0,
              f"{len(shards)} shards")
        found_children.append(name)

    # Check all expected children present
    for ec in expected_children:
        present = ec in found_children
        check(f"  Expected child '{ec}' on disk", present)

    return child_shards


def test_tar_iteration(child_shards: dict, samples_per_child: int = 3):
    section("Stage 2 — Tar iteration + payload extraction")
    all_ok = True
    child_results = {}

    for child_name, shards in child_shards.items():
        if not shards:
            check(f"  {child_name}: no shards", False)
            all_ok = False
            continue

        shard = random.choice(shards)
        sample_count = 0
        image_ok = 0
        image_black = 0
        image_bad = 0
        conv_ok = 0
        conv_bad = 0

        for sample in iter_tar_grouped_samples(shard):
            image_bytes, json_data, caption = extract_sample_payload(sample)

            # Image
            if image_bytes is None:
                image_bad += 1
            else:
                img = load_image_from_bytes(image_bytes)
                if img is None:
                    image_bad += 1
                elif is_black(img):
                    image_black += 1
                else:
                    image_ok += 1

            # Conversation
            conv = build_web_conversation(json_data, caption)
            if conv and len(conv) >= 1:
                conv_ok += 1
            else:
                conv_bad += 1

            sample_count += 1
            if sample_count >= samples_per_child:
                break

        child_results[child_name] = dict(
            samples=sample_count, image_ok=image_ok,
            image_black=image_black, image_bad=image_bad,
            conv_ok=conv_ok, conv_bad=conv_bad,
        )

        img_pass = image_ok > 0 and image_bad == 0 and image_black == 0
        conv_pass = conv_ok > 0 and conv_bad == 0

        check(
            f"  {child_name}: images decoded",
            img_pass,
            f"ok={image_ok} black={image_black} bad={image_bad} / {sample_count} samples"
        )
        check(
            f"  {child_name}: conversations built",
            conv_pass,
            f"ok={conv_ok} bad={conv_bad} / {sample_count} samples"
        )
        if not (img_pass and conv_pass):
            all_ok = False

    return all_ok, child_results


def test_dataset_yields(web_root: str, processor, fast_tokenizer,
                        samples_per_child: int = 3, max_seq_length: int = 512):
    section("Stage 3 — KIWebDataset.__iter__ (full tokenization pipeline)")

    REQUIRED_KEYS = {
        "input_ids", "attention_mask", "labels",
        "has_action", "fast_token_start", "fast_token_len",
    }
    VISION_KEYS = {"pixel_values", "image_grid_thw"}

    all_ok = True
    child_dirs = sorted(
        d for d in os.listdir(web_root)
        if os.path.isdir(os.path.join(web_root, d))
    )

    for name in child_dirs:
        child_path = os.path.join(web_root, name)
        try:
            ds = KIWebDataset(
                root_dir=child_path,
                processor=processor,
                fast_tokenizer=fast_tokenizer,
                shuffle=False,
                buffer_size=10,
                max_seq_length=max_seq_length,
                chunk_size=30,
                rank=0,
                world_size=1,
                split="train",
                val_ratio=0.05,
                media_type="image",
            )

            if not ds.items:
                check(f"  {name}: dataset built", False, "zero shards after split filter")
                all_ok = False
                continue

            check(f"  {name}: dataset built", True, f"{len(ds.items)} shards")

            got = 0
            missing_vision = 0
            shape_errors = []

            for sample in ds:
                if sample is None:
                    continue

                # Required keys
                missing = REQUIRED_KEYS - set(sample.keys())
                if missing:
                    shape_errors.append(f"missing keys: {missing}")
                    break

                # has_action must be False for web
                if sample["has_action"]:
                    shape_errors.append("has_action=True on web sample (should be False)")

                # input_ids shape
                ids = sample["input_ids"]
                if ids.shape[0] != max_seq_length:
                    shape_errors.append(
                        f"input_ids shape {ids.shape} ≠ max_seq_length {max_seq_length}"
                    )

                # labels: at least some non-(-100) positions
                labels = sample["labels"]
                if (labels == -100).all():
                    shape_errors.append("all labels are -100 (nothing to learn)")

                # Vision tensors present?
                if not VISION_KEYS.intersection(sample.keys()):
                    missing_vision += 1

                # pixel_values non-zero?
                if "pixel_values" in sample:
                    pv = sample["pixel_values"]
                    if pv.abs().max().item() == 0:
                        shape_errors.append("pixel_values is all-zero (blank image in tensor)")

                got += 1
                if got >= samples_per_child:
                    break

            ok = got >= 1 and not shape_errors
            detail = f"yielded {got} samples"
            if missing_vision:
                detail += f" | {missing_vision} missing vision tensors (⚠️)"
            if shape_errors:
                detail += " | ERRORS: " + "; ".join(shape_errors[:3])
            check(f"  {name}: samples yielded + validated", ok, detail)

            if not ok:
                all_ok = False

        except Exception as e:
            check(f"  {name}: dataset construction", False, str(e))
            traceback.print_exc()
            all_ok = False

    return all_ok


def test_collation(web_root: str, processor, fast_tokenizer,
                   batch_size: int = 2, max_seq_length: int = 512):
    section("Stage 4 — ki_collate_fn + DataLoader batch shape")

    # Pick one child to build a quick DataLoader
    child_dirs = sorted(
        d for d in os.listdir(web_root)
        if os.path.isdir(os.path.join(web_root, d))
    )
    if not child_dirs:
        check("collation test", False, "no children found")
        return False

    child_path = os.path.join(web_root, child_dirs[0])
    child_name = child_dirs[0]

    try:
        ds = KIWebDataset(
            root_dir=child_path,
            processor=processor,
            fast_tokenizer=fast_tokenizer,
            shuffle=False,
            buffer_size=20,
            max_seq_length=max_seq_length,
            chunk_size=30,
            rank=0,
            world_size=1,
            split="train",
            val_ratio=0.05,
            media_type="image",
        )

        loader = DataLoader(
            ds,
            batch_size=batch_size,
            num_workers=0,
            collate_fn=ki_collate_fn,
        )

        batch = None
        for b in loader:
            if b:
                batch = b
                break

        if batch is None:
            check(f"  {child_name}: DataLoader yielded a batch", False, "got empty batch")
            return False

        errors = []
        B = batch_size

        # input_ids: [B, seq_len]
        if "input_ids" in batch:
            shape = tuple(batch["input_ids"].shape)
            if shape[0] != B or shape[1] != max_seq_length:
                errors.append(f"input_ids shape {shape} ≠ [{B},{max_seq_length}]")
        else:
            errors.append("input_ids missing from batch")

        # has_action: [B] all False
        if "has_action" in batch:
            if batch["has_action"].any():
                errors.append("has_action=True in web batch (should all be False)")
        else:
            errors.append("has_action missing from batch")

        # action_trajectory must be None for all-web batch
        if batch.get("action_trajectory") is not None:
            errors.append("action_trajectory is not None for all-web batch")

        # pixel_values should exist
        if "pixel_values" not in batch:
            errors.append("pixel_values missing from batch (no vision tokens)")
        else:
            pv = batch["pixel_values"]
            if pv.abs().max().item() == 0.0:
                errors.append("pixel_values all-zero (blank image tensor in batch)")
            else:
                check(
                    f"  {child_name}: pixel_values non-zero",
                    True,
                    f"shape={tuple(pv.shape)}  max={pv.abs().max().item():.4f}"
                )

        # image_grid_thw
        if "image_grid_thw" not in batch:
            errors.append("image_grid_thw missing from batch")
        else:
            check(f"  {child_name}: image_grid_thw present", True,
                  f"shape={tuple(batch['image_grid_thw'].shape)}")

        ok = len(errors) == 0
        check(
            f"  {child_name}: batch shape/content validation",
            ok,
            f"input_ids={tuple(batch['input_ids'].shape)}" +
            (f" | ERRORS: {'; '.join(errors)}" if errors else "")
        )
        return ok

    except Exception as e:
        check(f"  {child_name}: DataLoader/collation", False, str(e))
        traceback.print_exc()
        return False


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default=None,
                   help="Path to Qwen model checkpoint with processor. "
                        "Defaults to ./qwen_checkpoint/checkpoint-30000 then ./Qwen3-VL-2B-Instruct.")
    p.add_argument("--web_root", default="/data/post_training/Full_training_dataset/Dataset_web")
    p.add_argument("--samples_per_child", type=int, default=5,
                   help="Samples to pull from each web child dataset.")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--max_seq_length", type=int, default=512,
                   help="Keep short for speed during smoke test.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)

    # Resolve model path
    if args.model_path is None:
        candidates = [
            os.path.join(PROJ, "qwen_checkpoint", "checkpoint-30000"),
            os.path.join(PROJ, "Qwen3-VL-2B-Instruct"),
        ]
        for c in candidates:
            if os.path.isdir(c):
                args.model_path = c
                break
    if args.model_path is None or not os.path.isdir(args.model_path):
        print(f"❌  Could not find model path. Pass --model_path explicitly.")
        sys.exit(1)

    print(f"\n{'='*64}")
    print(f"  KI Web DataLoader Smoke Test")
    print(f"{'='*64}")
    print(f"  web_root         : {args.web_root}")
    print(f"  model_path       : {args.model_path}")
    print(f"  samples_per_child: {args.samples_per_child}")
    print(f"  batch_size       : {args.batch_size}")
    print(f"  max_seq_length   : {args.max_seq_length}")
    print(f"{'='*64}")

    # Load processor + fast tokenizer
    print("\nLoading processor …", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    tok = processor.tokenizer
    if tok.convert_tokens_to_ids("<|action_start|>") is None:
        tok.add_special_tokens({"additional_special_tokens": ["<|action_start|>"]})

    fast_tok_path = os.path.join(PROJ, "src", "tokenizer")
    fast_tokenizer = FastActionTokenizer.load(fast_tok_path)
    print(f"  FAST tokenizer loaded from {fast_tok_path}")
    print("  Processor + FAST tokenizer loaded.\n")

    # Run stages
    child_shards = test_shard_discovery(args.web_root)
    _, _ = test_tar_iteration(child_shards, args.samples_per_child)
    test_dataset_yields(args.web_root, processor, fast_tokenizer,
                        args.samples_per_child, args.max_seq_length)
    test_collation(args.web_root, processor, fast_tokenizer,
                   args.batch_size, args.max_seq_length)

    # Final summary
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    failed = total - passed

    print(f"\n{'='*64}")
    print(f"  SUMMARY: {passed}/{total} checks passed", end="")
    if failed:
        print(f"  |  {failed} FAILED ❌")
        print(f"\n  Failed checks:")
        for name, ok, detail in results:
            if not ok:
                print(f"    ✗ {name}  →  {detail}")
    else:
        print(f"  ✅")
    print(f"{'='*64}\n")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
