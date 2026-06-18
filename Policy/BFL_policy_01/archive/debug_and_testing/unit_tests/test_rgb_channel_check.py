"""
test_rgb_channel_check.py
=========================
Visual sanity-check for the R<->B channel fix in KISubtaskDataset.

Uses the REAL full_training_dataset.py pipeline (KISubtaskDataset + AutoProcessor),
the same decord.VideoReader path that training uses, to load frames and
show side-by-side:

  LEFT  (red bar)   — BEFORE fix: dataset_name forced to "WRONG" → no swap applied
  RIGHT (green bar) — AFTER  fix: dataset_name = "Robotwin"      → swap applied

Instructions
------------
Run from the project root inside the qwen3vl conda env:

    conda activate qwen3vl
    cd <project_root>
    python scripts/test_rgb_channel_check.py

Output saved to:
    scripts/rgb_check_output/

Optional env-var overrides:
    MODEL_PATH=<path>        checkpoint to load processor from
    SUBTASK_DATA_ROOT=<path> parent of Dataset/Robotwin
    NUM_EPISODES=5           how many episodes to visualise
    FRAME_IDX=0              which frame inside each episode
"""

import os, sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

# ── project root on sys.path (mirrors train_full_training_joint.sh: PYTHONPATH="$PROJECT_DIR:$PYTHONPATH") ──
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
_root = str(PROJECT_DIR)
if _root not in sys.path:
    sys.path.insert(0, _root)

# ── config ────────────────────────────────────────────────────────────────────
SUBTASK_DATA_ROOT = os.environ.get(
    "SUBTASK_DATA_ROOT",
    str(PROJECT_DIR / "Dataset"),
)
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    str(PROJECT_DIR / "qwen_checkpoint" / "checkpoint-30000"),
)
ROBOTWIN_ROOT = os.path.join(SUBTASK_DATA_ROOT, "Robotwin")
NUM_EPISODES  = int(os.environ.get("NUM_EPISODES", "5"))
FRAME_IDX     = int(os.environ.get("FRAME_IDX", "0"))
OUT_DIR       = PROJECT_DIR / "scripts" / "rgb_check_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── imports that require qwen3vl env ─────────────────────────────────────────
print("Loading processor from checkpoint (this takes ~10 seconds)...")
from transformers import AutoProcessor
from src.data.full_training_dataset import KISubtaskDataset  # noqa: E402

processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Processor loaded.\n")

# ── helpers ───────────────────────────────────────────────────────────────────

def label_image(arr: np.ndarray, text: str, bg: tuple) -> Image.Image:
    img = Image.fromarray(arr.astype(np.uint8))
    bar_h = 18
    labeled = Image.new("RGB", (img.width, img.height + bar_h), bg)
    draw = ImageDraw.Draw(labeled)
    draw.rectangle([0, 0, img.width, bar_h], fill=bg)
    draw.text((4, 2), text, fill=(255, 255, 255))
    labeled.paste(img, (0, bar_h))
    return labeled


def make_side_by_side(before: np.ndarray, after: np.ndarray,
                      cam: str, episode: str) -> Image.Image:
    b_lbl = (f"BEFORE fix  "
             f"R={before[:,:,0].mean():.1f} G={before[:,:,1].mean():.1f} B={before[:,:,2].mean():.1f}")
    a_lbl = (f"AFTER  fix  "
             f"R={after[:,:,0].mean():.1f} G={after[:,:,1].mean():.1f} B={after[:,:,2].mean():.1f}")

    b_img = label_image(before, b_lbl, bg=(120, 0, 0))
    a_img = label_image(after,  a_lbl, bg=(0, 80, 0))

    gap = 4
    w = b_img.width + gap + a_img.width
    h = max(b_img.height, a_img.height) + 20
    canvas = Image.new("RGB", (w, h), (40, 40, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"{cam}  |  {episode}  |  frame {FRAME_IDX}", fill=(200, 200, 200))
    canvas.paste(b_img, (0, 20))
    canvas.paste(a_img, (b_img.width + gap, 20))
    return canvas


def build_dataset(dataset_name_override: str) -> KISubtaskDataset:
    """Instantiate KISubtaskDataset and override dataset_name to control the fix."""
    ds = KISubtaskDataset(
        root_dir=ROBOTWIN_ROOT,
        processor=processor,
        shuffle=False,
        buffer_size=10,
        max_seq_length=2048,
        chunk_size=30,
        split="train",
        media_type="video",
    )
    # Override dataset_name to simulate before/after the fix:
    #   "Robotwin"  → swap applied   (AFTER fix)
    #   anything else → swap skipped (BEFORE fix)
    ds.dataset_name = dataset_name_override
    return ds


def load_frame_via_pipeline(ds: KISubtaskDataset,
                             chunk: str, episode_stem: str) -> list:
    """Call the real _load_images() used during training."""
    return ds._load_images(
        episode_stem=episode_stem,
        chunk_name=chunk,
        frame_idx=FRAME_IDX,
    )


def find_episodes(ds: KISubtaskDataset, n: int) -> list:
    """Return up to n (chunk, stem) pairs that exist on disk."""
    seen = []
    cam = ds.available_cameras[0]
    cam_dir = os.path.join(ds.videos_dir, cam)
    for chunk in sorted(os.listdir(cam_dir)):
        chunk_path = os.path.join(cam_dir, chunk)
        if not os.path.isdir(chunk_path):
            continue
        for ep in sorted(os.listdir(chunk_path)):
            if ep.endswith(".mp4"):
                seen.append((chunk, ep.replace(".mp4", "")))
            if len(seen) >= n:
                return seen
    return seen


# ── main ──────────────────────────────────────────────────────────────────────

def run():
    print("=" * 70)
    print("RGB Channel Fix — Real full_training_dataset Pipeline Check")
    print(f"  Using KISubtaskDataset._load_images() + decord.VideoReader")
    print(f"  Robotwin root  : {ROBOTWIN_ROOT}")
    print(f"  Episodes       : {NUM_EPISODES}   Frame: {FRAME_IDX}")
    print(f"  Output dir     : {OUT_DIR}")
    print("=" * 70)

    # build two dataset handles — only dataset_name differs
    ds_after  = build_dataset("Robotwin")   # fix ACTIVE  — swap applied
    ds_before = build_dataset("__BEFORE__") # fix INACTIVE — no swap

    print(f"\nCameras discovered: {ds_after.available_cameras}\n")

    episodes = find_episodes(ds_after, NUM_EPISODES)
    if not episodes:
        print(f"ERROR: no episodes found under {ds_after.videos_dir}")
        sys.exit(1)

    # summary table header
    print(f"{'Episode':<20} {'Camera':<35} "
          f"{'BEF R':>6} {'BEF B':>6} {'AFT R':>6} {'AFT B':>6}  Match?")
    print("-" * 90)

    all_pages = []

    for chunk, stem in episodes:
        ep_pages = []

        imgs_before = load_frame_via_pipeline(ds_before, chunk, stem)
        imgs_after  = load_frame_via_pipeline(ds_after,  chunk, stem)

        for i, cam in enumerate(ds_after.available_cameras):
            if i >= len(imgs_before) or i >= len(imgs_after):
                print(f"  SKIP {cam} — image not returned by pipeline")
                continue

            bef = np.array(imgs_before[i])
            aft = np.array(imgs_after[i])

            r_bef = bef[:,:,0].mean(); b_bef = bef[:,:,2].mean()
            r_aft = aft[:,:,0].mean(); b_aft = aft[:,:,2].mean()
            match = "YES ✓" if abs(r_aft - b_bef) < 2 else "NO  ✗"

            print(f"{stem:<20} {cam:<35} "
                  f"{r_bef:>6.1f} {b_bef:>6.1f} {r_aft:>6.1f} {b_aft:>6.1f}  {match}")

            ep_pages.append(make_side_by_side(bef, aft, cam, stem))

        if ep_pages:
            total_h = sum(p.height for p in ep_pages) + (len(ep_pages) - 1) * 6
            max_w   = max(p.width  for p in ep_pages)
            page    = Image.new("RGB", (max_w, total_h), (20, 20, 20))
            y = 0
            for p in ep_pages:
                page.paste(p, (0, y)); y += p.height + 6
            all_pages.append((stem, page))

    print()

    for stem, page in all_pages:
        out = OUT_DIR / f"{stem}_rgb_check.png"
        page.save(out)
        print(f"Saved: {out}")

    if all_pages:
        combined_h = sum(p.height for _, p in all_pages) + (len(all_pages)-1)*10
        max_w      = max(p.width  for _, p in all_pages)
        combined   = Image.new("RGB", (max_w, combined_h), (10,10,10))
        y = 0
        for _, p in all_pages:
            combined.paste(p, (0, y)); y += p.height + 10
        combined_path = OUT_DIR / "all_episodes_combined.png"
        combined.save(combined_path)
        print(f"\nCombined grid : {combined_path}")

    print("\nDone.")
    print("  LEFT  (red)   = BEFORE fix — what the model WAS seeing (swapped channels)")
    print("  RIGHT (green) = AFTER  fix — what the model NOW sees   (correct RGB)")
    print(f"\n  Loaded via: KISubtaskDataset._load_images() → decord.VideoReader")


if __name__ == "__main__":
    run()
