#!/usr/bin/env python3
"""
Fast sampled image/video integrity checker for KI training datasets.

Randomly samples up to --sample-n media files per dataset sub-directory and checks:
  - corrupt files (PIL / decord cannot open/decode a frame)
  - zeroed / all-black frames (>= --zero-thresh fraction of pixels are zero)

Also prints a file-count summary (total media files on disk per dataset).

Usage:
    # Sampled check across all Dataset_Subtask children:
    python tools/check_image_integrity.py \
        /data/post_training/Full_training_dataset/Dataset_Subtask \
        --all-children --sample-n 200 --show-paths

    # Full exhaustive check (slow for large video sets):
    python tools/check_image_integrity.py /path/to/root --all-children --sample-n 0

    # Web tar shards (samples 50 images per shard):
    python tools/check_image_integrity.py /path/to/Dataset_web --all-children --web
"""

import argparse
import io
import os
import random
import sys
import tarfile
import time

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # same as training code

try:
    import decord
    from decord import VideoReader
    decord.bridge.set_bridge("native")
    _DECORD = True
except ImportError:
    _DECORD = False

IMG_EXTS = (".jpg", ".jpeg", ".png")
VID_EXTS = (".mp4",)


# ── helpers ──────────────────────────────────────────────────────────────────

def is_zeroed(img: Image.Image, thresh: float = 0.99) -> bool:
    arr = np.array(img.convert("RGB"))
    return float((arr == 0).all(axis=-1).mean()) >= thresh


def walk_media(root_dir: str, exts: tuple) -> list:
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(exts):
                paths.append(os.path.join(dirpath, f))
    return paths


def check_image_file(fpath: str, zero_thresh: float):
    """Returns ('ok'|'corrupt'|'zeroed', detail_str)."""
    try:
        img = Image.open(fpath)
        img.load()
        img = img.convert("RGB")
        if is_zeroed(img, zero_thresh):
            return "zeroed", fpath
        return "ok", ""
    except Exception as e:
        return "corrupt", f"{fpath}  [{e}]"


def check_video_file(fpath: str, zero_thresh: float):
    """Returns ('ok'|'corrupt'|'zeroed', detail_str)."""
    if not _DECORD:
        return "skip", "decord not installed"
    try:
        vr = VideoReader(fpath)
        mid = max(0, len(vr) // 2)
        frame = vr[mid].asnumpy()
        img = Image.fromarray(frame).convert("RGB")
        if is_zeroed(img, zero_thresh):
            return "zeroed", fpath
        return "ok", ""
    except Exception as e:
        return "corrupt", f"{fpath}  [{e}]"


# ── per-dataset check ─────────────────────────────────────────────────────────

def check_dataset(root: str, sample_n: int, zero_thresh: float, show_paths: bool) -> dict:
    result = dict(root=root, img_total=0, vid_total=0,
                  sampled=0, ok=0, corrupt=[], zeroed=[])

    images_dir = os.path.join(root, "images")
    videos_dir = os.path.join(root, "videos")

    img_files, vid_files = [], []
    if os.path.isdir(images_dir):
        img_files = walk_media(images_dir, IMG_EXTS)
    if os.path.isdir(videos_dir):
        vid_files = walk_media(videos_dir, VID_EXTS)

    result["img_total"] = len(img_files)
    result["vid_total"] = len(vid_files)

    all_files = img_files + vid_files
    if not all_files:
        result["skipped"] = True
        result["reason"] = "no images/ or videos/ media found"
        return result

    # Sample
    if sample_n > 0 and len(all_files) > sample_n:
        sample = random.sample(all_files, sample_n)
    else:
        sample = all_files

    result["sampled"] = len(sample)
    t0 = time.time()

    for i, fpath in enumerate(sample):
        if fpath.lower().endswith(VID_EXTS):
            status, detail = check_video_file(fpath, zero_thresh)
        else:
            status, detail = check_image_file(fpath, zero_thresh)

        if status == "ok":
            result["ok"] += 1
        elif status == "corrupt":
            result["corrupt"].append(detail)
        elif status == "zeroed":
            result["zeroed"].append(detail)
        # 'skip' (no decord) — just ignore

        # Progress every 50 files
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (len(sample) - i - 1) / rate if rate > 0 else 0
            print(f"    [{i+1}/{len(sample)}] checked  "
                  f"({rate:.1f} files/s, ~{remaining:.0f}s remaining)", flush=True)

    return result


def check_web_root(root: str, zero_thresh: float, show_paths: bool,
                   samples_per_shard: int = 50) -> dict:
    shards = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".tar"):
                shards.append(os.path.join(dirpath, f))
    shards.sort()

    total = ok = 0
    corrupt, zeroed = [], []
    for shard in shards:
        try:
            tf = tarfile.open(shard, mode="r")
        except Exception as e:
            corrupt.append(f"{shard}  [tar open: {e}]")
            continue
        checked = 0
        try:
            for m in tf:
                if not m.isfile():
                    continue
                if not any(m.name.lower().endswith(ext) for ext in IMG_EXTS):
                    continue
                total += 1
                try:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    img = Image.open(io.BytesIO(raw))
                    img.load()
                    img = img.convert("RGB")
                    if is_zeroed(img, zero_thresh):
                        zeroed.append(f"{shard}::{m.name}")
                    else:
                        ok += 1
                except Exception as e:
                    corrupt.append(f"{shard}::{m.name}  [{e}]")
                checked += 1
                if checked >= samples_per_shard:
                    break
        finally:
            tf.close()

    return dict(root=root, shards=len(shards),
                img_total=total, vid_total=0,
                sampled=total, ok=ok,
                corrupt=corrupt, zeroed=zeroed)


# ── main ─────────────────────────────────────────────────────────────────────

def print_result(r: dict, show_paths: bool):
    if r.get("skipped"):
        print(f"  SKIPPED: {r['reason']}")
        return 0, 0

    print(f"  Images on disk  : {r['img_total']:,}")
    print(f"  Videos on disk  : {r['vid_total']:,}")
    if "shards" in r:
        print(f"  Tar shards      : {r['shards']:,}")
    print(f"  Sampled/checked : {r['sampled']:,}")
    print(f"  OK              : {r['ok']:,}")
    print(f"  Corrupt         : {len(r['corrupt'])}  {'⚠️' if r['corrupt'] else '✅'}")
    print(f"  Zeroed/black    : {len(r['zeroed'])}  {'⚠️' if r['zeroed'] else '✅'}")

    if show_paths:
        if r["corrupt"]:
            print("\n  --- Corrupt ---")
            for s in r["corrupt"]:
                print(f"    {s}")
        if r["zeroed"]:
            print("\n  --- Zeroed/black ---")
            for s in r["zeroed"]:
                print(f"    {s}")

    return len(r["corrupt"]), len(r["zeroed"])


def main():
    p = argparse.ArgumentParser(description="Sampled KI dataset media integrity checker.")
    p.add_argument("root", help="Dataset root or parent dir (with --all-children).")
    p.add_argument("--all-children", action="store_true",
                   help="Iterate over sub-directories of root, one check per sub-dir.")
    p.add_argument("--web", action="store_true",
                   help="Root is a web-dataset directory; scan tar shards.")
    p.add_argument("--sample-n", type=int, default=200,
                   help="Max files to sample per dataset (0 = exhaustive, default 200).")
    p.add_argument("--zero-thresh", type=float, default=0.99,
                   help="Black-pixel fraction to flag as zeroed (default 0.99).")
    p.add_argument("--show-paths", action="store_true",
                   help="Print paths of every bad file.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    args = p.parse_args()

    random.seed(args.seed)

    roots = []
    if args.all_children:
        for name in sorted(os.listdir(args.root)):
            child = os.path.join(args.root, name)
            if os.path.isdir(child):
                roots.append(child)
    else:
        roots = [args.root]

    grand_corrupt = grand_zeroed = 0

    for root in roots:
        print(f"\n{'='*64}")
        print(f"Dataset : {os.path.basename(root)}")
        print(f"Path    : {root}")
        t0 = time.time()

        if args.web:
            r = check_web_root(root, args.zero_thresh, args.show_paths)
        else:
            r = check_dataset(root, args.sample_n, args.zero_thresh, args.show_paths)

        nc, nz = print_result(r, args.show_paths)
        grand_corrupt += nc
        grand_zeroed += nz
        print(f"  Elapsed         : {time.time()-t0:.1f}s")

    print(f"\n{'='*64}")
    print(f"GRAND TOTAL across {len(roots)} dataset(s):")
    print(f"  Corrupt  : {grand_corrupt}  {'⚠️' if grand_corrupt else '✅'}")
    print(f"  Zeroed   : {grand_zeroed}  {'⚠️' if grand_zeroed else '✅'}")

    if grand_corrupt + grand_zeroed > 0:
        print(
            "\n⚠️  Problematic media found. These would produce silent black\n"
            "   fallback frames during training. Remove or re-export them."
        )
        sys.exit(1)
    else:
        print("\n✅ All sampled media files look clean.")


if __name__ == "__main__":
    main()
