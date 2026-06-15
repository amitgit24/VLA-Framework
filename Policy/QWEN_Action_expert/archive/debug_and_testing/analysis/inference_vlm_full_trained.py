#!/usr/bin/env python3
"""VLM-only subtask prediction comparison across multiple KI checkpoints.

Builds the same `Qwen3RobotPolicyKI` instance per checkpoint as
`inference/inference_full_training.py`, but only invokes the VLM/`model.generate()` portion
of `policy.predict()` (steps 1-2 in src/policy_full_training.py) so we can compare how the
subtask text drifts across checkpoints for identical inputs. The action expert
and KV transform are loaded by the policy constructor as a side-effect, but
are not run.

Checkpoints saved by the training pipeline contain only weight files; the
config / tokenizer / preprocessor files needed by `from_pretrained` are auto-
staged from `--base_model_dir` (default: $PROJECT_DIR/qwen_checkpoint/checkpoint-30000,
matching MODEL_PATH in scripts/env/ki.env). If a checkpoint stored
`patch_embed.proj.weight` in Linear 2D shape (--use_linear_patch was active at
training save time, before the _save_checkpoint_conv3d_compat fix), the stager
reshapes it back to Conv3d before load and the policy applies the linear-patch
swap afterwards.

Example:
    python inference/inference_vlm_full_trained.py \\
        --checkpoints /path/to/checkpoint-30000 /path/to/checkpoint-36000 \\
        --dataset_root /path/to/Dataset/Robotwin \\
        --dataset_name Robotwin \\
        --num_samples 20 \\
        --seed 42
"""

import argparse
import ast
import datetime as _dt
import gc
import os
import random
import shutil
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import torch
from PIL import Image

_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Two entries needed:
#   - src/  so this file's `from policy_full_training import …` works
#   - project root  so action_expert.py's `from src.qwen_mrope import …` works
sys.path.insert(0, os.path.join(_PROJECT_DIR, "src"))
sys.path.insert(0, _PROJECT_DIR)
from data._gripper_convention import action_column_name, canonicalise  # noqa: E402
from policy_full_training import Qwen3RobotPolicyKI  # noqa: E402


def find_parquet_files(data_dir):
    out = []
    if not os.path.exists(data_dir):
        return out
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".parquet"):
                out.append(os.path.join(root, f))
    return sorted(out)


def _discover_cameras(videos_dir):
    cams = []
    if os.path.exists(videos_dir):
        for entry in sorted(os.listdir(videos_dir)):
            if os.path.isdir(os.path.join(videos_dir, entry)):
                cams.append(entry)
    return cams


_VIDEO_READER_CACHE = {}


def _get_video_reader(video_path):
    """Cache VideoReaders so repeated frame lookups on the same episode are fast."""
    vr = _VIDEO_READER_CACHE.get(video_path)
    if vr is not None:
        return vr
    from decord import VideoReader  # imported lazily so the import error is informative
    vr = VideoReader(video_path)
    _VIDEO_READER_CACHE[video_path] = vr
    return vr


def _load_frame_images(videos_dir, cameras, chunk_name, episode_stem, frame_idx):
    """Extract one PIL frame per camera from the per-episode MP4 files.

    Robotwin layout: videos/<camera>/<chunk>/<episode>.mp4 with frame indices
    aligned 1-to-1 with parquet rows.
    """
    images = []
    video_filename = f"{episode_stem}.mp4"
    for cam in cameras:
        candidates = [
            os.path.join(videos_dir, cam, chunk_name, video_filename),
            os.path.join(videos_dir, cam, video_filename),
        ]
        loaded = False
        for p in candidates:
            if os.path.exists(p):
                try:
                    vr = _get_video_reader(p)
                    safe_idx = min(frame_idx, len(vr) - 1)
                    frame_np = vr[safe_idx].asnumpy()  # (H, W, 3) uint8 RGB
                    images.append(Image.fromarray(frame_np))
                    loaded = True
                    break
                except Exception as e:
                    print(f"  [warn] failed to read frame {frame_idx} from {p}: {e}")
        if not loaded:
            images.append(Image.new("RGB", (336, 336), color="black"))
    return images


def get_n_random_samples(dataset_root, dataset_name, n, max_attempts_per_sample=50):
    """Pick `n` distinct random (parquet, frame_idx) samples and load their
    images, instruction, canonical state, and ground-truth subtask.
    """
    data_dir = os.path.join(dataset_root, "data")
    videos_dir = os.path.join(dataset_root, "videos")
    parquet_files = find_parquet_files(data_dir)
    if not parquet_files:
        raise ValueError(f"No .parquet files found in {data_dir}")

    cameras = _discover_cameras(videos_dir)
    if not cameras:
        raise ValueError(f"No camera subdirectories found in {videos_dir}")

    state_col = action_column_name(dataset_name)
    samples = []
    seen = set()
    attempts = 0
    max_attempts = n * max_attempts_per_sample

    while len(samples) < n and attempts < max_attempts:
        attempts += 1
        fp = random.choice(parquet_files)
        try:
            df = pd.read_parquet(fp)
        except Exception as e:
            print(f"  [warn] failed to read {fp}: {e}")
            continue
        if len(df) == 0:
            continue

        frame_idx = random.randint(0, max(0, len(df) - 31))
        key = (fp, frame_idx)
        if key in seen:
            continue

        frame_data = df.iloc[frame_idx].to_dict()

        instruction = frame_data.get("instruction", "Do the task.")
        if isinstance(instruction, (list, np.ndarray)):
            instruction = instruction[0] if len(instruction) > 0 else "Do the task."
        instruction = str(instruction)

        gt_subtask = frame_data.get("subtask_annotation", "<MISSING>")
        if isinstance(gt_subtask, (list, np.ndarray)):
            gt_subtask = gt_subtask[0] if len(gt_subtask) > 0 else "<MISSING>"
        gt_subtask = str(gt_subtask)

        raw_state = frame_data.get(state_col, None)
        if raw_state is None:
            continue
        if isinstance(raw_state, str):
            raw_state = np.array(ast.literal_eval(raw_state), dtype=np.float32)
        else:
            raw_state = np.array(raw_state, dtype=np.float32)
        state_canonical = canonicalise(raw_state, dataset_name)
        if state_canonical is None:
            continue

        episode_stem = os.path.splitext(os.path.basename(fp))[0]
        rel = os.path.relpath(fp, data_dir)
        chunk_name = rel.split(os.sep)[0] if os.sep in rel else ""

        images = _load_frame_images(videos_dir, cameras, chunk_name, episode_stem, frame_idx)

        seen.add(key)
        samples.append({
            "parquet_path": fp,
            "episode_stem": episode_stem,
            "frame_idx": frame_idx,
            "instruction": instruction,
            "gt_subtask": gt_subtask,
            "state": state_canonical,
            "images": images,
            "camera_names": list(cameras),
        })

    if len(samples) < n:
        raise RuntimeError(
            f"Could only collect {len(samples)} valid samples after {attempts} attempts "
            f"(requested {n}). Check dataset_root / dataset_name."
        )
    return samples


# Files that must come from the base Qwen3-VL model for from_pretrained to work.
# Training checkpoints only persist model weights; config/tokenizer/preprocessor
# are sourced from the original base model directory.
_BASE_AUX_FILES = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)

# Weight files we expect to find inside a training checkpoint dir.
_CKPT_WEIGHT_FILES = (
    "model.safetensors",
    "model.safetensors.index.json",
)


def _stage_model_safetensors(src_path, dst_path, base_model_dir):
    """Copy model.safetensors into the merge dir, reshaping
    `patch_embed.proj.weight` from Linear [out, in*T*H*W] back to Conv3d
    [out, in, T, H, W] if needed. Training scripts that use --use_linear_patch
    save the weight in Linear shape — but Qwen3VLForConditionalGeneration's
    config still declares a Conv3d patch_embed, so from_pretrained refuses to
    load the 2D weight into a 5D slot. Reshape here, then re-apply the Linear
    swap on the loaded model so the runtime path matches training.

    Returns True if the checkpoint stored a Linear-shape patch_embed (signal
    that the model needs the linear patch swap applied after load).
    """
    from safetensors.torch import load_file, save_file

    sd = load_file(src_path, device="cpu")
    needs_linear_patch = False

    # Read conv3d target shape from the base model config (avoids hard-coding).
    import json
    with open(os.path.join(base_model_dir, "config.json")) as fh:
        cfg = json.load(fh)
    vis_cfg = cfg.get("vision_config", cfg)
    hidden = vis_cfg.get("hidden_size", 1024)
    in_ch = vis_cfg.get("in_channels", 3)
    t_patch = vis_cfg.get("temporal_patch_size", 2)
    p = vis_cfg.get("patch_size", 16)
    conv3d_shape = (hidden, in_ch, t_patch, p, p)

    for key in list(sd.keys()):
        if "patch_embed.proj.weight" in key and sd[key].ndim == 2:
            sd[key] = sd[key].reshape(conv3d_shape).contiguous()
            needs_linear_patch = True

    save_file(sd, dst_path)
    return needs_linear_patch


def _build_merged_checkpoint_dir(checkpoint_path, base_model_dir):
    """Create a tmp directory with VLM weights from `checkpoint_path` +
    config/tokenizer/preprocessor symlinked from `base_model_dir`. Returns
    (tmp_dir, needs_linear_patch). Caller is responsible for cleanup.
    """
    if not os.path.exists(base_model_dir):
        raise FileNotFoundError(f"base_model_dir does not exist: {base_model_dir}")

    tmpdir = tempfile.mkdtemp(prefix="vlm_ckpt_merge_")

    aux_linked = 0
    for fname in _BASE_AUX_FILES:
        src = os.path.join(base_model_dir, fname)
        if os.path.exists(src):
            os.symlink(src, os.path.join(tmpdir, fname))
            aux_linked += 1
    if aux_linked == 0:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise FileNotFoundError(
            f"No config/tokenizer files found in base_model_dir '{base_model_dir}'. "
            "Expected at least config.json."
        )

    needs_linear_patch = False
    main_st = os.path.join(checkpoint_path, "model.safetensors")
    if os.path.exists(main_st):
        # Stage (with possible reshape) rather than symlink.
        needs_linear_patch = _stage_model_safetensors(
            main_st, os.path.join(tmpdir, "model.safetensors"), base_model_dir
        )
        weights_linked = 1
    else:
        weights_linked = 0

    idx = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.exists(idx):
        os.symlink(idx, os.path.join(tmpdir, "model.safetensors.index.json"))

    # Also link any sharded model-*.safetensors files (HuggingFace naming).
    for fname in os.listdir(checkpoint_path):
        if fname.startswith("model-") and fname.endswith(".safetensors"):
            os.symlink(
                os.path.join(checkpoint_path, fname),
                os.path.join(tmpdir, fname),
            )
            weights_linked += 1
    if weights_linked == 0:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise FileNotFoundError(
            f"No model.safetensors found in checkpoint '{checkpoint_path}'."
        )

    # Symlink the action-expert / KV-transform weights so Qwen3RobotPolicyKI's
    # auto-detection in src/policy_full_training.py:147-155 picks them up. They aren't run
    # by this script, but the policy constructor loads them as a side-effect.
    for fname in ("action_expert.pth", "mixed_transform.pth"):
        src = os.path.join(checkpoint_path, fname)
        if os.path.exists(src):
            os.symlink(src, os.path.join(tmpdir, fname))

    return tmpdir, needs_linear_patch


def _load_policy(checkpoint_path, base_model_dir, stats_dir, cholesky_path,
                 dataset_name, cholesky_shrink_beta, num_expert_layers,
                 use_linear_patch_cli):
    """Build a Qwen3RobotPolicyKI exactly like inference_full_training.py does, auto-staging
    config/tokenizer/preprocessor files from `base_model_dir` if the checkpoint
    only contains weights. Returns the policy."""
    has_config = os.path.exists(os.path.join(checkpoint_path, "config.json"))
    merge_dir = None
    needs_linear_patch_auto = False
    if has_config:
        load_dir = checkpoint_path
    else:
        if not base_model_dir:
            raise FileNotFoundError(
                f"config.json not found in '{checkpoint_path}' and --base_model_dir "
                "was not provided. Either copy config/tokenizer files into the "
                "checkpoint directory or pass --base_model_dir pointing at the "
                "original Qwen3-VL model directory."
            )
        merge_dir, needs_linear_patch_auto = _build_merged_checkpoint_dir(
            checkpoint_path, base_model_dir
        )
        load_dir = merge_dir

    use_linear_patch = use_linear_patch_cli or needs_linear_patch_auto
    if needs_linear_patch_auto and not use_linear_patch_cli:
        print("  Linear patch auto-detected in checkpoint; enabling swap.")

    cholesky_dict = None
    if cholesky_path and os.path.exists(cholesky_path):
        cholesky_dict = {dataset_name: cholesky_path}

    try:
        policy = Qwen3RobotPolicyKI(
            checkpoint_path=load_dir,
            stats_dir=stats_dir,
            embodiment_cholesky_paths=cholesky_dict,
            cholesky_shrink_beta=cholesky_shrink_beta,
            use_linear_patch=use_linear_patch,
            num_expert_layers=num_expert_layers,
        )
    finally:
        if merge_dir is not None:
            shutil.rmtree(merge_dir, ignore_errors=True)

    return policy


@torch.no_grad()
def _generate_subtask(policy, images, instruction,
                      max_new_tokens, do_sample, temperature, top_p):
    """Mirror src/policy_full_training.py:287-310 (steps 1-2 of predict()): build the
    [vision + instruction + Robot_subtask] prompt and generate the subtask text.
    The action expert / KV transform are NOT invoked."""
    model = policy.model
    processor = policy.processor
    device = policy.device
    conversation = [{"role": "user", "content": []}]
    for _ in images:
        conversation[0]["content"].append({"type": "image"})
    conversation[0]["content"].append(
        {"type": "text", "text": f"{instruction} [Robot_subtask]"}
    )
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=images, return_tensors="pt").to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        use_cache=True,
        return_dict_in_generate=True,
        do_sample=do_sample,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    gen_out = model.generate(**inputs, **gen_kwargs)
    new_tokens = gen_out.sequences[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _save_iteration_inputs(iter_dir, sample, iter_idx):
    os.makedirs(iter_dir, exist_ok=True)
    for i, (img, cam_name) in enumerate(zip(sample["images"], sample["camera_names"])):
        safe_cam = cam_name.replace(os.sep, "_")
        img.save(os.path.join(iter_dir, f"cam_{i}_{safe_cam}.jpg"))
    state_str = np.array2string(
        sample["state"], precision=4, suppress_small=True, separator=", "
    )
    with open(os.path.join(iter_dir, "input.txt"), "w") as f:
        f.write(f"Iteration:   {iter_idx}\n")
        f.write(f"Parquet:     {sample['parquet_path']}\n")
        f.write(f"Episode:     {sample['episode_stem']}\n")
        f.write(f"Frame index: {sample['frame_idx']}\n")
        f.write(f"Cameras:     {', '.join(sample['camera_names'])}\n")
        f.write(f"Instruction: {sample['instruction']}\n")
        f.write(f"GT subtask:  {sample['gt_subtask']}\n")
        f.write(f"State:       {state_str}\n")


def _save_iteration_results(iter_dir, sample, predictions, ckpt_labels):
    with open(os.path.join(iter_dir, "results.txt"), "w") as f:
        f.write(f"Episode:     {sample['episode_stem']}\n")
        f.write(f"Frame index: {sample['frame_idx']}\n")
        f.write(f"Instruction: {sample['instruction']}\n")
        f.write(f"GT subtask:  {sample['gt_subtask']}\n")
        f.write("=" * 60 + "\n")
        width = max((len(lbl) for lbl in ckpt_labels), default=0)
        for lbl in ckpt_labels:
            pred = predictions.get(lbl, "<no output>")
            f.write(f"[{lbl.ljust(width)}] -> {pred}\n")


def _save_summary(output_dir, samples, all_predictions, ckpt_labels):
    path = os.path.join(output_dir, "summary.tsv")

    def _clean(s):
        return str(s).replace("\t", " ").replace("\n", " ").replace("\r", " ")

    with open(path, "w") as f:
        header = ["iter", "episode", "frame", "instruction", "gt_subtask"] + ckpt_labels
        f.write("\t".join(header) + "\n")
        for i, sample in enumerate(samples, start=1):
            preds = all_predictions[i - 1]
            row = [
                f"{i:02d}",
                _clean(sample["episode_stem"]),
                str(sample["frame_idx"]),
                _clean(sample["instruction"]),
                _clean(sample["gt_subtask"]),
            ] + [_clean(preds.get(lbl, "<no output>")) for lbl in ckpt_labels]
            f.write("\t".join(row) + "\n")


def _save_run_config(output_dir, args, ckpt_labels):
    with open(os.path.join(output_dir, "run_config.txt"), "w") as f:
        f.write(f"Timestamp:        {_dt.datetime.now().isoformat()}\n")
        f.write(f"Base model dir:   {args.base_model_dir}\n")
        f.write(f"Dataset root:     {args.dataset_root}\n")
        f.write(f"Dataset name:     {args.dataset_name}\n")
        f.write(f"Num samples:      {args.num_samples}\n")
        f.write(f"Seed:             {args.seed}\n")
        f.write(f"Use linear patch: {args.use_linear_patch}\n")
        f.write(f"max_new_tokens:   {args.max_new_tokens}\n")
        f.write(f"do_sample:        {args.do_sample}\n")
        f.write(f"temperature:      {args.temperature}\n")
        f.write(f"top_p:            {args.top_p}\n")
        f.write("Checkpoints:\n")
        for lbl, path in zip(ckpt_labels, args.checkpoints):
            f.write(f"  [{lbl}] {path}\n")


def _ckpt_label(path):
    return os.path.basename(os.path.normpath(path)) or path


def _dedupe_labels(labels):
    counts = {}
    out = []
    for lbl in labels:
        if labels.count(lbl) == 1:
            out.append(lbl)
        else:
            counts[lbl] = counts.get(lbl, 0) + 1
            out.append(f"{lbl}#{counts[lbl]}")
    return out


def main():
    parser = argparse.ArgumentParser(
        description="VLM-only subtask prediction comparison across KI checkpoints."
    )
    parser.add_argument("--checkpoints", type=str, nargs="+", required=True,
                        help="One or more checkpoint directories. Each must contain "
                             "config.json + tokenizer files + Qwen3-VL weights.")
    parser.add_argument("--dataset_root", type=str, required=True,
                        help="Dataset root, e.g. /path/to/Dataset/Robotwin")
    parser.add_argument("--dataset_name", type=str, default="Robotwin",
                        help="Canonical dataset name (default: Robotwin)")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Number of distinct frames to evaluate (default: 20)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory. Default: "
                             "inference/vlm_subtask_comparison/<timestamp>/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_model_dir", type=str, default=None,
                        help="Directory containing the original Qwen3-VL config/tokenizer/"
                             "preprocessor files. Required if the checkpoint dirs only "
                             "store model weights (typical for training checkpoints). "
                             "Default: $PROJECT_DIR/qwen_checkpoint/checkpoint-30000 "
                             "(matches MODEL_PATH in scripts/env/ki.env).")
    parser.add_argument("--use_linear_patch", action="store_true",
                        help="Apply Conv3d->Linear patch to vision encoder. "
                             "Auto-enabled if a checkpoint stores patch_embed.proj.weight "
                             "in Linear 2D shape.")
    parser.add_argument("--stats_dir", type=str, default=None,
                        help="Dir with action_mu.npy / action_sigma.npy. "
                             "Default: dataset_root/norm_stats_delta (matches inference_full_training.py).")
    parser.add_argument("--cholesky_path", type=str, default=None,
                        help="Per-embodiment Cholesky .npy. "
                             "Default: dataset_root/norm_stats_delta/action_correlation_cholesky.npy.")
    parser.add_argument("--cholesky_shrink_beta", type=float, default=0.5)
    parser.add_argument("--num_expert_layers", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable sampling (default: greedy)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.base_model_dir is None:
        project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        args.base_model_dir = os.path.join(project_dir, "qwen_checkpoint", "checkpoint-30000")

    if args.stats_dir is None:
        args.stats_dir = os.path.join(args.dataset_root, "norm_stats_delta")
    if args.cholesky_path is None:
        candidate = os.path.join(args.dataset_root, "norm_stats_delta",
                                 "action_correlation_cholesky.npy")
        if os.path.exists(candidate):
            args.cholesky_path = candidate

    if args.output_dir is None:
        ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "vlm_subtask_comparison",
            ts,
        )
    os.makedirs(args.output_dir, exist_ok=True)

    ckpt_labels = _dedupe_labels([_ckpt_label(p) for p in args.checkpoints])

    print("=" * 70)
    print("VLM-only subtask comparison")
    print("=" * 70)
    print(f"Output dir:     {args.output_dir}")
    print(f"Base model dir: {args.base_model_dir}")
    print(f"Checkpoints ({len(args.checkpoints)}):")
    for lbl, p in zip(ckpt_labels, args.checkpoints):
        print(f"  [{lbl}] {p}")
    print("=" * 70)

    print(f"\nSampling {args.num_samples} frames from {args.dataset_root} ...")
    samples = get_n_random_samples(args.dataset_root, args.dataset_name, args.num_samples)
    print(f"Collected {len(samples)} samples.")

    print("\nWriting per-iteration inputs ...")
    for i, sample in enumerate(samples, start=1):
        iter_dir = os.path.join(args.output_dir, f"iteration_{i:02d}")
        _save_iteration_inputs(iter_dir, sample, i)

    _save_run_config(args.output_dir, args, ckpt_labels)

    all_predictions = [dict() for _ in samples]

    for ckpt_idx, (lbl, ckpt_path) in enumerate(zip(ckpt_labels, args.checkpoints), start=1):
        print(f"\n[{ckpt_idx}/{len(args.checkpoints)}] Loading checkpoint: {lbl}")
        print(f"    {ckpt_path}")
        try:
            policy = _load_policy(
                checkpoint_path=ckpt_path,
                base_model_dir=args.base_model_dir,
                stats_dir=args.stats_dir,
                cholesky_path=args.cholesky_path,
                dataset_name=args.dataset_name,
                cholesky_shrink_beta=args.cholesky_shrink_beta,
                num_expert_layers=args.num_expert_layers,
                use_linear_patch_cli=args.use_linear_patch,
            )
        except Exception as e:
            print(f"  [error] failed to load checkpoint {lbl}: {e}")
            for preds in all_predictions:
                preds[lbl] = f"<load failed: {e}>"
            continue

        for i, sample in enumerate(samples, start=1):
            try:
                pred = _generate_subtask(
                    policy,
                    images=sample["images"],
                    instruction=sample["instruction"],
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            except Exception as e:
                pred = f"<gen failed: {e}>"
            all_predictions[i - 1][lbl] = pred
            preview = pred if len(pred) < 80 else pred[:77] + "..."
            print(f"  iter {i:02d} | GT: {sample['gt_subtask'][:40]:<40} | pred: {preview}")

        del policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nWriting per-iteration results.txt and summary.tsv ...")
    for i, sample in enumerate(samples, start=1):
        iter_dir = os.path.join(args.output_dir, f"iteration_{i:02d}")
        _save_iteration_results(iter_dir, sample, all_predictions[i - 1], ckpt_labels)
    _save_summary(args.output_dir, samples, all_predictions, ckpt_labels)

    print("=" * 70)
    print(f"Done. Outputs at: {args.output_dir}")
    print(f"  - {args.num_samples} iteration folders")
    print(f"  - summary.tsv")
    print(f"  - run_config.txt")
    print("=" * 70)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
