"""
Industry-Standard Data Loading with Processing in Workers

Refined for Qwen3-VL:
1. Robust Collation for variable resolution (torch.cat on pixel_values and image_grid_thw).
2. Pattern-based Label Masking (finding <|im_start|>assistant).
3. Support for discretized action tokens (<bin_xxx>).
"""

import os
import json
import random
import logging
import io
import time
import ast
import zlib
import ctypes
from typing import List, Tuple

import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
import pandas as pd
import webdataset as wds
import numpy as np
from PIL import Image, ImageFile

try:
    Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except (AttributeError, ImportError):
    pass

from transformers import AutoProcessor

try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def find_files_fast(directory: str, extensions: Tuple[str, ...]) -> List[str]:
    matches = []
    if not os.path.exists(directory):
        return matches
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(extensions):
                matches.append(os.path.join(root, f))
    return matches


def is_markup_data(data: bytes) -> bool:
    if not data:
        return False

    # FIX: Check Magic Numbers first to avoid false positives
    if data.startswith(b"\xff\xd8"):  # JPEG
        return False
    if data.startswith(b"\x89PNG"):  # PNG
        return False
    if data.startswith(b"RIFF") and len(data) > 12 and data[8:12] == b"WEBP":  # WEBP
        return False

    chunk = data[:1024].lstrip(b"\xef\xbb\xbf\xff\xfe\x00\x00\xfe\xff \t\r\n")
    if not chunk:
        return False
    chunk_lower = chunk.lower()
    signatures = [
        b"<!doctype",
        b"<html",
        b"<svg",
        b"<?xml",
        b"<head",
        b"<meta",
        b"<body",
        b"<div",
        b"<p",
        b"<script",
        b'"error":',
        b'"status":',
        b'"message":',
        b"the specified bucket",
        b"the specified key",
        b"access denied",
    ]
    return any(sig in chunk_lower for sig in signatures)


def get_assistant_mask_index(ids: torch.Tensor, assistant_pattern: List[int]) -> int:
    """Finds the end of the assistant start pattern to mask the labels."""
    content = ids.tolist()
    n = len(assistant_pattern)
    for i in range(len(content) - n + 1):
        if content[i : i + n] == assistant_pattern:
            return i + n
    return -1


class ProcessedIterableDataset(IterableDataset):
    def __init__(
        self,
        root_dir,
        processor,
        action_processor=None,
        shuffle=True,
        buffer_size=100,
        frames_per_episode=1,
        max_seq_length=2048,
        rank=0,
        world_size=1,
        chunk_size=30,
        dataset_type="action",  # "action" or "subtask"
        split="train",
        val_ratio=0.15,
        start_episode=None,
        end_episode=None,
    ):
        self.root_dir = root_dir
        self.processor = processor
        self.action_processor = action_processor
        self.shuffle = shuffle
        # Cap buffer size for processed tensors to avoid OOM (Processed tensors are huge)
        self.buffer_size = min(buffer_size, 50)
        self.frames_per_episode = frames_per_episode
        self.max_seq_length = max_seq_length
        self.rank = rank
        self.world_size = world_size
        self.chunk_size = chunk_size
        self.dataset_type = dataset_type
        self.split = split
        self.start_episode = start_episode
        self.end_episode = end_episode
        self.val_ratio = val_ratio
        self.data_dir = os.path.join(root_dir, "data")
        self.meta_dir = os.path.join(root_dir, "meta")
        self.videos_dir = os.path.join(root_dir, "videos")

        # Action Token Mapping Anchor
        # Qwen Vocab Size - 1 - 200
        self.vocab_size = len(self.processor.tokenizer)
        self.mapping_anchor = self.vocab_size - 1 - 200
        self.im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        # Fallback if not found (Qwen usually has it)
        if self.im_end_id is None:
            self.im_end_id = self.processor.tokenizer.eos_token_id

        self.dataset_name = os.path.basename(root_dir)

        # Load Dataset Stats for Normalization
        self.dataset_stats = {}
        stats_path = os.path.join(self.root_dir, "dataset_stats.json")
        # If not found in root, check current dir
        if not os.path.exists(stats_path):
            stats_path = "dataset_stats.json"

        if os.path.exists(stats_path):
            try:
                with open(stats_path, "r") as f:
                    self.dataset_stats = json.load(f)

                # FIX: Handle per-dataset flat-format stats files
                # If the loaded JSON has keys like "state"/"action" at top level
                # (flat format) instead of dataset-name keys, wrap it.
                top_keys = set(self.dataset_stats.keys())
                flat_indicators = {"state", "action", "p01", "p99", "dim"}
                if top_keys and top_keys.issubset(flat_indicators):
                    # This is a per-dataset flat stats file, wrap under dataset name
                    self.dataset_stats = {self.dataset_name: self.dataset_stats}
                    logger.info(f"Wrapped flat stats for {self.dataset_name}")

                # CRITICAL FIX: Handle naming mismatch for R1_Lite_Dataset
                if (
                    self.dataset_name == "R1_Lite_Dataset"
                    and "R1_lite_14d_Dataset" in self.dataset_stats
                ):
                    self.dataset_stats[self.dataset_name] = self.dataset_stats[
                        "R1_lite_14d_Dataset"
                    ]

                # FIX: Case-insensitive fallback for dataset name matching
                if self.dataset_name not in self.dataset_stats:
                    name_lower = self.dataset_name.lower()
                    for key in self.dataset_stats:
                        if key.lower() == name_lower:
                            self.dataset_stats[self.dataset_name] = self.dataset_stats[
                                key
                            ]
                            logger.info(
                                f"Mapped stats key '{key}' -> '{self.dataset_name}' (case-insensitive)"
                            )
                            break

                # Check if current dataset has stats
                if (
                    self.dataset_name not in self.dataset_stats
                    and self.dataset_type != "web"
                ):
                    logger.warning(
                        f"No normalization stats found for dataset: {self.dataset_name} in {stats_path}"
                    )

            except Exception as e:
                logger.warning(f"Failed to load dataset stats: {e}")
                pass

        # --- Action delta mask (behaviour-style per-dim delta vs absolute) ---
        # RoboTwin 14-dim layout: 6 left arm + 1 left gripper + 6 right arm + 1 right gripper.
        # Arm joints train on deltas (action_{t+k} - state_t); grippers train on
        # absolute commands (binary 0/1 — no delta). Mirrors behaviour's
        # `make_bool_mask(-3, 3, -1, 7, -1, 7, -1)` per-arm pattern.
        self.delta_mask = np.array(
            [True] * 6 + [False] + [True] * 6 + [False], dtype=bool
        )

        # --- Action normalisation (behaviour-style delta + z-score) ---
        # Load per-(timestep, dim) mu and sigma so the dataset can return
        # normalised actions matching what behaviour's flow-matching policy
        # regresses against. For arm-joint dims:
        #     target[t, d] = action[start_t + 1 + t, d] - state[start_t, d]
        # For gripper dims (mask=False):
        #     target[t, d] = action[start_t + 1 + t, d]
        # Then z-score per (t, d):
        #     normalised[t, d] = (target[t, d] - mu[t, d]) / sigma[t, d]
        # action_correlation_cholesky.npy is calibrated for these normalised
        # targets, so the noise in flow-matching is on the right scale.
        self.action_mu = None
        self.action_sigma = None
        norm_stats_dir = os.path.join(self.root_dir, "norm_stats")
        mu_path = os.path.join(norm_stats_dir, "action_mu.npy")
        sigma_path = os.path.join(norm_stats_dir, "action_sigma.npy")
        if os.path.exists(mu_path) and os.path.exists(sigma_path):
            try:
                self.action_mu = np.load(mu_path).astype(np.float32)        # [chunk_size, action_dim]
                self.action_sigma = np.load(sigma_path).astype(np.float32)  # [chunk_size, action_dim]
                # Floor sigma to avoid divide-by-zero on near-constant dims
                self.action_sigma = np.maximum(self.action_sigma, 1e-6)
                logger.info(
                    f"Loaded action normalisation stats: mu {self.action_mu.shape}, "
                    f"sigma {self.action_sigma.shape} from {norm_stats_dir}"
                )
            except Exception as e:
                logger.warning(f"Failed to load action mu/sigma stats: {e}")
                self.action_mu = None
                self.action_sigma = None
        else:
            logger.warning(
                f"action_mu.npy / action_sigma.npy not found in {norm_stats_dir}. "
                "Continuous actions will be passed through RAW (not behaviour-aligned)."
            )

        # Discover cameras
        self.available_cameras = self._discover_cameras()

        if self.rank == 0:
            logger.debug(
                f"Dataset {os.path.basename(self.root_dir)} - videos_dir={self.videos_dir}"
            )
            logger.debug(f"Found cameras: {self.available_cameras}")

            # Debug video structure for RoboTwin
            if "RoboTwin" in self.root_dir and os.path.exists(self.videos_dir):
                logger.debug(
                    f"RoboTwin First-level dirs: {os.listdir(self.videos_dir)[:5]}"
                )
                cam_sample = (
                    self.available_cameras[0] if self.available_cameras else None
                )
                if cam_sample:
                    cam_path = os.path.join(self.videos_dir, cam_sample)
                    logger.debug(
                        f"RoboTwin Camera dir contents: {os.listdir(cam_path)[:5]}"
                    )

        if self.available_cameras:
            if self.rank == 0:
                logger.info(
                    f"Dataset {os.path.basename(self.root_dir)}: Found cameras: {self.available_cameras}"
                )
        else:
            if self.rank == 0:
                logger.warning(
                    f"Dataset {os.path.basename(self.root_dir)}: No video cameras found in {self.videos_dir}"
                )

        # Optimization: Detect chunks first to avoid scanning millions of files at init
        self.mode = "files"
        self.items = []

        if os.path.exists(self.data_dir):
            # Check for chunk directories
            potential_chunks = sorted(
                [
                    os.path.join(self.data_dir, d)
                    for d in os.listdir(self.data_dir)
                    if os.path.isdir(os.path.join(self.data_dir, d)) and "chunk" in d
                ]
            )

            if potential_chunks:
                # OPTIMIZATION: If we have very few chunks, load balancing across many workers is poor.
                # In that case, we should expand chunks into files to distribute the load.
                # Threshold: If chunks < 32 (arbitrary, but covers our 16-48 worker case)
                if len(potential_chunks) < 32:
                    self.mode = "files"
                    self.items = []
                    for chunk in potential_chunks:
                        # find_files_fast already defined in this module
                        chunk_files = sorted(find_files_fast(chunk, (".parquet",)))
                        for f in chunk_files:
                            # Parse episode index if available
                            try:
                                ep_idx = int(
                                    os.path.basename(f).split("_")[1].split(".")[0]
                                )
                                if (
                                    self.start_episode is not None
                                    and ep_idx < self.start_episode
                                ):
                                    continue
                                if (
                                    self.end_episode is not None
                                    and ep_idx > self.end_episode
                                ):
                                    continue
                            except Exception:
                                pass

                            # Deterministic Split Logic
                            h = zlib.adler32(os.path.basename(f).encode("utf-8")) % 100
                            if self.split == "train":
                                if h >= (self.val_ratio * 100):
                                    self.items.append(f)
                            elif self.split == "val":
                                if h < (self.val_ratio * 100):
                                    self.items.append(f)
                    # logging.info(f"Initialized {root_dir} in FILE mode (expanded from {len(potential_chunks)} chunks -> {len(self.items)} files)")
                else:
                    self.mode = "chunks"
                    self.items = potential_chunks
                    # logging.info(f"Initialized {root_dir} in CHUNK mode ({len(self.items)} chunks)")
            else:
                self.mode = "files"
                all_files = sorted(find_files_fast(self.data_dir, (".parquet",)))
                self.items = []
                for f in all_files:
                    # Parse episode index if available
                    try:
                        ep_idx = int(os.path.basename(f).split("_")[1].split(".")[0])
                        if (
                            self.start_episode is not None
                            and ep_idx < self.start_episode
                        ):
                            continue
                        if self.end_episode is not None and ep_idx > self.end_episode:
                            continue
                    except Exception:
                        pass

                    # Deterministic Split Logic
                    h = zlib.adler32(os.path.basename(f).encode("utf-8")) % 100
                    if self.split == "train":
                        if h >= (self.val_ratio * 100):
                            self.items.append(f)
                    elif self.split == "val":
                        if h < (self.val_ratio * 100):
                            self.items.append(f)
                # logging.info(f"Initialized {root_dir} in FILE mode ({len(self.items)} files)")

        self.metadata = {}

        # Pre-calculate assistant pattern tokens for masking
        # <|im_start|>assistant\n
        self.assistant_pattern = self.processor.tokenizer.encode(
            "<|im_start|>assistant", add_special_tokens=False
        ) + [198]

        meta_file = os.path.join(self.meta_dir, "episodes.jsonl")
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r") as f:
                    for line in f:
                        try:
                            d = json.loads(line)
                            if "episode_index" in d:
                                self.metadata[d["episode_index"]] = d
                        except Exception:
                            pass
            except Exception:
                pass

        # Load Subtask Annotations (Map ID -> Text) if needed
        self.subtask_mapping = {}
        if self.dataset_type == "subtask":
            # Assume file is at annotations/subtask_annotations.jsonl
            sub_anno_path = os.path.join(
                self.root_dir, "annotations", "subtask_annotations.jsonl"
            )
            if os.path.exists(sub_anno_path):
                try:
                    with open(sub_anno_path, "r") as f:
                        for line in f:
                            try:
                                d = json.loads(line)
                                if "subtask_index" in d and "subtask" in d:
                                    # Ensure index is integer for robust lookup
                                    idx = int(d["subtask_index"])
                                    self.subtask_mapping[idx] = d["subtask"]
                            except Exception:
                                pass
                    # logging.info(f"Loaded {len(self.subtask_mapping)} subtask annotations for {self.dataset_name}")
                except Exception as e:
                    logger.warning(
                        f"Failed to load subtask annotations for {self.dataset_name}: {e}"
                    )

    def _discover_cameras(self) -> List[str]:
        """Discover available camera types in the videos directory."""
        cameras = set()
        if not os.path.exists(self.videos_dir):
            if self.rank == 0:
                logger.debug(f"videos_dir does not exist: {self.videos_dir}")
            return []

        if self.rank == 0:
            logger.debug(f"Scanning videos_dir: {self.videos_dir}")

        # SPECIAL CASE: RoboTwin - structure: videos/cam/chunk/episode.mp4
        # The camera directories contain "observation.images" prefix
        sample_dirs = os.listdir(self.videos_dir)
        robottwin_style = any("observation.images" in d for d in sample_dirs)

        if robottwin_style:
            if self.rank == 0:
                logger.debug(
                    f"Detected RoboTwin-style structure for {self.dataset_name}"
                )
            for item in os.listdir(self.videos_dir):
                item_path = os.path.join(self.videos_dir, item)
                if os.path.isdir(item_path) and "observation.images" in item:
                    # Check if this camera dir has chunk subdirs with mp4 files OR direct mp4 files
                    has_media = False
                    try:
                        contents = os.listdir(item_path)
                        if any(s.endswith(".mp4") for s in contents):
                            has_media = True
                        else:
                            for sub in contents:
                                sub_path = os.path.join(item_path, sub)
                                if os.path.isdir(sub_path) and "chunk" in sub.lower():
                                    if any(
                                        s.endswith(".mp4") for s in os.listdir(sub_path)
                                    ):
                                        has_media = True
                                        break
                    except Exception as e:
                        pass
                    if has_media:
                        cameras.add(item)
            if self.rank == 0:
                logger.debug(f"RoboTwin-style found cameras: {cameras}")
            return sorted(list(cameras))

        # STANDARD CASE for other datasets
        # Supported structures:
        # 1. videos/cam/episode.mp4  (flat)
        # 2. videos/chunk/cam/episode.mp4  (Droid/Bridge style)

        for item in os.listdir(self.videos_dir):
            item_path = os.path.join(self.videos_dir, item)
            if not os.path.isdir(item_path):
                continue

            # If item itself is a chunk directory (contains "chunk"), skip it and check its subdirs
            if "chunk" in item.lower():
                for sub in os.listdir(item_path):
                    sub_path = os.path.join(item_path, sub)
                    if os.path.isdir(sub_path):
                        sub_contents = os.listdir(sub_path)
                        if any(s.endswith(".mp4") for s in sub_contents):
                            cameras.add(sub)
                continue

            # Item is NOT a chunk directory
            sub_items = os.listdir(item_path)

            # Case 1: Flat structure - item IS a camera (has .mp4 files directly)
            if any(s.endswith(".mp4") for s in sub_items):
                cameras.add(item)
                continue

            # Case 2: Droid/Bridge style - item is chunk, sub is camera
            for sub in sub_items:
                sub_path = os.path.join(item_path, sub)
                if os.path.isdir(sub_path):
                    try:
                        sub_contents = os.listdir(sub_path)
                        if any(s.endswith(".mp4") for s in sub_contents):
                            # This is chunk dir containing camera dirs
                            cameras.add(sub)
                    except Exception:
                        pass

        # print(f"DEBUG: Found cameras: {cameras}", flush=True)
        return sorted(list(cameras))

    def _safe_parse(self, val):
        """Safely parses stringified lists/arrays into numpy arrays."""
        if val is None:
            return None
        if isinstance(val, (list, np.ndarray)):
            # If empty list/array
            if len(val) == 0:
                return np.array([], dtype=np.float32)
            return np.array(val, dtype=np.float32)
        if isinstance(val, str):
            try:
                # Try AST literal eval (handles [1, 2, 3])
                parsed = ast.literal_eval(val)
                return np.array(parsed, dtype=np.float32)
            except Exception:
                # Fallback for space-separated
                try:
                    content = val.replace("[", "").replace("]", "").replace("\n", " ")
                    if "," in content:
                        nums = [float(x) for x in content.split(",") if x.strip()]
                    else:
                        nums = [float(x) for x in content.split() if x.strip()]
                    return np.array(nums, dtype=np.float32)
                except Exception:
                    return None
        return None

    def _normalize_data(self, data, stats, key):
        """Normalizes data to [-1, 1] using 1-99 percentile stats."""
        if key not in stats:
            return data

        try:
            p01 = np.array(stats[key]["p01"], dtype=np.float32)
            p99 = np.array(stats[key]["p99"], dtype=np.float32)

            # Ensure dims match (handle potential mismatches gracefully)
            if data.shape[-1] != p01.shape[0]:
                return data

            # Avoid division by zero
            denom = p99 - p01
            denom[denom == 0] = 1.0

            # Normalize: 2 * (x - min) / (max - min) - 1
            norm = 2.0 * (data - p01) / denom - 1.0

            # Clip to [-1, 1]
            return np.clip(norm, -1.0, 1.0)
        except Exception:
            return data

    def _process_sample(
        self,
        frame_data,
        images,
        metadata,
        is_video=False,
        action_chunk=None,
        state_data=None,
    ):
        try:
            instruction = metadata.get(
                "tasks", frame_data.get("instruction", "Do the task.")
            )
            if isinstance(instruction, list):
                instruction = instruction[0] if instruction else "Do the task."

            # Append Subtask Tag BEFORE state (after instruction, before state)
            if self.dataset_type == "subtask":
                instruction = f"{instruction} [Robot subtask]"

            # Inject Robot State if available
            if state_data is not None:
                try:
                    # Ensure it's a numpy array
                    s_arr = np.array(state_data, dtype=np.float32)
                    if s_arr.size > 0:
                        # Normalize using dataset stats to [-1, 1]
                        s_arr = self._normalize_data(
                            s_arr,
                            self.dataset_stats.get(self.dataset_name, {}),
                            "state",
                        )

                        # Binning Logic: Range [-1, 1] -> [0, 255]
                        # 1. Clip to safe range (already done in normalize but double check)
                        s_arr = np.clip(s_arr, -1.0, 1.0)
                        # 2. Normalize to [0, 1]
                        s_arr = (s_arr + 1.0) / 2.0
                        # 3. Scale to [0, 255] and round
                        s_bins = np.round(s_arr * 255).astype(int)
                        # 4. Convert to string
                        state_str = " ".join(map(str, s_bins.tolist()))

                        # Append to instruction
                        instruction = f"{instruction} state : {state_str}"
                except Exception as e:
                    # logger.warning(f"Failed to process state data: {e}")
                    pass

            # Construct content
            user_content = []
            videos_to_process = []
            if is_video:
                videos_to_process = images
                if images and isinstance(images[0], Image.Image):
                    videos_to_process = [images]
                for i, _ in enumerate(videos_to_process):
                    user_content.append(
                        {"type": "video", "video": videos_to_process[i]}
                    )
            else:
                for img in images:
                    user_content.append({"type": "image", "image": img})

            user_content.append({"type": "text", "text": instruction})

            # 1. Subtask Annotation (Intent)
            subtask_text = frame_data.get("subtask_annotation", "")
            if isinstance(subtask_text, (list, np.ndarray)) and len(subtask_text) > 0:
                subtask_text = str(subtask_text[0])
            elif not isinstance(subtask_text, str):
                subtask_text = str(subtask_text)

            # 2. Continuous Action Chunk — behaviour-aligned per-dim delta + z-score.
            # RoboTwin layout (14 dims):
            #     [0..5]  left arm joints   → DELTA (action - state)
            #     [6]     left gripper      → ABSOLUTE (binary command, no delta)
            #     [7..12] right arm joints  → DELTA
            #     [13]    right gripper     → ABSOLUTE
            # Mirrors behaviour's per-arm pattern (arm joints delta, gripper absolute).
            # Then we z-score with per-(timestep, dim) mu/sigma — this matches what
            # action_correlation_cholesky.npy was calibrated for.
            continuous_actions = None
            if self.dataset_type == "action":
                if action_chunk is not None and len(action_chunk) > 0:
                    continuous_actions = np.asarray(action_chunk, dtype=np.float32)
                else:
                    continuous_actions = np.asarray(
                        frame_data.get("action", []), dtype=np.float32
                    )

                # Ensure correct shape [chunk_size, dim]
                if continuous_actions.ndim == 1:
                    continuous_actions = continuous_actions[None, :]

                # --- (a) Per-dim delta: subtract state on arm-joint dims, keep gripper absolute ---
                if state_data is not None:
                    state_arr = np.asarray(state_data, dtype=np.float32)
                    if state_arr.shape[-1] == continuous_actions.shape[-1]:
                        D = continuous_actions.shape[-1]
                        if self.delta_mask is not None and self.delta_mask.shape[-1] == D:
                            mask = self.delta_mask  # [D] bool
                            # subtract state only where mask is True
                            continuous_actions[:, mask] = (
                                continuous_actions[:, mask] - state_arr[None, mask]
                            )
                        else:
                            # No mask available — fall back to behaviour's RoboTwin default
                            # rather than the (incorrect) all-dims-delta.
                            continuous_actions = continuous_actions - state_arr[None, :]
                    else:
                        if not getattr(self, "_warned_state_action_shape", False):
                            logger.warning(
                                f"state dim {state_arr.shape[-1]} != action dim "
                                f"{continuous_actions.shape[-1]}; skipping delta transform."
                            )
                            self._warned_state_action_shape = True

                # --- (b) Per-(timestep, dim) z-score normalisation ---
                if self.action_mu is not None and self.action_sigma is not None:
                    T_chunk = continuous_actions.shape[0]
                    if (
                        self.action_mu.shape[0] >= T_chunk
                        and self.action_mu.shape[1] == continuous_actions.shape[1]
                    ):
                        mu = self.action_mu[:T_chunk]
                        sigma = self.action_sigma[:T_chunk]
                        continuous_actions = (continuous_actions - mu) / sigma
                    else:
                        if not getattr(self, "_warned_norm_shape", False):
                            logger.warning(
                                f"action_mu shape {self.action_mu.shape} incompatible with "
                                f"chunk shape {continuous_actions.shape}; skipping z-score."
                            )
                            self._warned_norm_shape = True

            # 3. Construct Assistant Content (Subtask Text Only)
            # We no longer use discrete action tokens (<bin_xxx>) in the VLM's vocab.
            # Instead, the VLM predicts the high-level intent (subtask).
            target_text = subtask_text if subtask_text else "Perform action"

            conversation = [
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": target_text}],
                },
            ]

            text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )

            # Manual patches for Qwen3-VL
            if (
                not is_video
                and "<|image_pad|>" not in text
                and "<|vision_start|>" not in text
            ):
                num_images = len(images)
                prefix = "".join(
                    ["<|vision_start|><|image_pad|><|vision_end|>"] * num_images
                )
                text = prefix + text

            if (
                is_video
                and "<|video_pad|>" not in text
                and "<|vision_start|>" not in text
            ):
                num_videos = len(videos_to_process)
                prefix = "".join(
                    ["<|vision_start|><|video_pad|><|vision_end|>"] * num_videos
                )
                text = prefix + text

            if is_video:
                inputs = self.processor(
                    text=[text],
                    videos=[videos_to_process],
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
            else:
                inputs = self.processor(
                    text=[text],
                    images=images,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )

            res = {
                "input_ids": inputs["input_ids"][0],
                "attention_mask": inputs["attention_mask"][0],
                "labels": inputs["input_ids"][0].clone(),
            }

            # Label Masking: Mask everything except the assistant's response
            assistant_pattern = [151644, 77091, 198]  # <|im_start|>assistant\n
            # Dynamically find the pattern in case vocab shifted
            try:
                assistant_tokens = self.processor.tokenizer.encode(
                    "<|im_start|>assistant\n", add_special_tokens=False
                )
                assistant_pattern = assistant_tokens
            except:
                pass

            mask_idx = get_assistant_mask_index(res["input_ids"], assistant_pattern)
            if mask_idx != -1:
                res["labels"][:mask_idx] = -100

            # Mask padding
            try:
                # CRITICAL FIX: Ensure inputs["input_ids"][0] and labels are same shape
                pad_mask = res["input_ids"] == self.processor.tokenizer.pad_token_id
                if res["labels"].shape == pad_mask.shape:
                    res["labels"][pad_mask] = -100
                else:
                    # Truncate labels to match mask or vice versa
                    min_len = min(res["labels"].size(0), pad_mask.size(0))
                    res["labels"][:min_len][pad_mask[:min_len]] = -100
            except Exception as e:
                pass

            if continuous_actions is not None:
                res["continuous_actions"] = torch.from_numpy(continuous_actions).float()

            if "pixel_values" in inputs:
                res["pixel_values"] = inputs["pixel_values"]
            if "pixel_values_videos" in inputs:
                res["pixel_values_videos"] = inputs["pixel_values_videos"]
            if "image_grid_thw" in inputs:
                res["image_grid_thw"] = inputs["image_grid_thw"]
            if "video_grid_thw" in inputs:
                res["video_grid_thw"] = inputs["video_grid_thw"]
            if "mm_token_type_ids" in inputs:
                res["mm_token_type_ids"] = inputs["mm_token_type_ids"][0]

            return res

        except Exception as e:
            logger.error(f"Sample processing error: {e}")
            return None

    def _process_parquet_file(self, fp, buffer):
        try:
            df = pd.read_parquet(fp)
            frames = df.to_dict(orient="records")
            if not frames:
                return
            ep_idx = (
                int(os.path.basename(fp).split("_")[1].split(".")[0])
                if "episode_" in fp
                else -1
            )
            meta = self.metadata.get(ep_idx, {})

            # Detect chunk from relative path; None if flat structure
            rel_path = os.path.relpath(fp, self.data_dir)
            if os.sep in rel_path:
                chunk = rel_path.split(os.sep)[0]
            else:
                chunk = None  # Flat structure, no chunk subdirectory

            # Ensure we have enough frames for the action chunk.
            # We use state at frame start_t and actions at frames
            # [start_t + 1, start_t + 1 + chunk_size), so we need
            # start_t + chunk_size < len(frames).
            max_start_idx = len(frames) - self.chunk_size - 1
            if max_start_idx < 0:
                # Episode too short for the requested chunk size
                return

            # Pick ONE random start index for static image mode
            # We no longer sample multiple frames over time for video
            start_t = random.randint(0, max_start_idx)

            # Resolve video paths
            video_paths = {}
            if "episode_" in os.path.basename(fp):
                episode_filename = os.path.basename(fp).split(".")[0] + ".mp4"
            else:
                episode_filename = f"episode_{ep_idx:06d}.mp4"
            for cam in self.available_cameras:
                vp = None
                if chunk is not None:
                    # RoboTwin structure: videos_dir/cam/chunk/episode.mp4
                    vp = os.path.join(self.videos_dir, cam, chunk, episode_filename)
                    if not os.path.exists(vp):
                        # Droid structure: videos_dir/chunk/cam/episode.mp4
                        vp = os.path.join(self.videos_dir, chunk, cam, episode_filename)
                else:
                    # Flat structure: videos_dir/cam/episode.mp4
                    vp = os.path.join(self.videos_dir, cam, episode_filename)

                if os.path.exists(vp):
                    video_paths[cam] = vp
                else:
                    # print(
                    #     f"DEBUG VID: cam={cam}, chunk={chunk}, tried={vp}, exists={os.path.exists(vp)}",
                    #     flush=True,
                    # )
                    pass

            vrs = {}
            if DECORD_AVAILABLE:
                for cam, vp in video_paths.items():
                    try:
                        vrs[cam] = VideoReader(vp)
                    except Exception as e:
                        logger.warning(f"VideoReader failed for {cam}: {vp} - {e}")

            # Collect SINGLE FRAME from ALL cameras (Multi-view Image Mode)
            current_images = []
            target_cameras = (
                self.available_cameras if self.available_cameras else ["default"]
            )

            for cam in target_cameras:
                image = None
                if cam in vrs:
                    vr = vrs[cam]
                    f_idx = max(0, min(start_t, len(vr) - 1))
                    try:
                        image = Image.fromarray(vr[f_idx].asnumpy())
                    except Exception as e:
                        logger.warning(
                            f"Frame extraction failed for {cam} at frame {f_idx}: {e}"
                        )

                if image is None:
                    # ALLOW PARTIAL: Skip specific camera, but continue if others exist
                    continue

                IMAGE_SIZE = 336  # max image side length (matches training)
                # Resize Logic: Max IMAGE_SIZE pixels (Min implicitly handled by ratio)
                # Resize anything larger down to IMAGE_SIZE max dimension
                w, h = image.size
                if max(w, h) > IMAGE_SIZE:
                    image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)

                current_images.append(image)

            if not current_images:
                # STRICT MODE: Skip if NO images found from ANY camera
                if get_worker_info() is None or get_worker_info().id == 0:
                    logger.warning(
                        f"SKIP: {self.dataset_name} - {fp} (All Images Failed Load) - cams_found={len(video_paths)} vrs_loaded={len(vrs)}"
                    )
                return

            # Extract FUTURE Action Chunk: actions at t+1 .. t+chunk_size.
            # The state at start_t is the policy's "current pose"; the chunk
            # is the immediate-future trajectory the policy must produce.
            # Together with delta+normalise below this matches behaviour's
            # "regress (action_{t+k} - state_t) in normalised space" target.
            action_chunk = None
            if self.dataset_type == "action":
                future_slice = frames[start_t + 1 : start_t + 1 + self.chunk_size]
                raw_chunk = [self._safe_parse(f.get("action", [])) for f in future_slice]
                # If ANY frame's action failed to parse, the chunk would be
                # short and torch.stack in collate_processed_batch would
                # raise a shape mismatch. Skip the sample instead — the
                # episode is still long enough that the next random start
                # will most likely succeed.
                if (
                    len(raw_chunk) != self.chunk_size
                    or any(x is None for x in raw_chunk)
                ):
                    return
                action_chunk = raw_chunk

            # Extract Robot State (proprioception) at the chosen index
            state_data = self._safe_parse(
                frames[start_t].get("observation.state", None)
            )

            # Process as static images (is_video=False) with action chunk
            # We pass current_images which is a list of [Image_view1, Image_view2, ...]
            processed = self._process_sample(
                frames[start_t],
                current_images,
                meta,
                is_video=False,
                action_chunk=action_chunk,
                state_data=state_data,
            )

            # MEMORY FIX: Explicitly clear large objects
            del vrs
            del current_images
            # import gc
            # gc.collect()  # Removed for performance (CPU bottleneck)

            if processed:
                # print(f"DEBUG_ACTION: Yielding sample from {fp}")
                if self.shuffle:
                    buffer.append(processed)
                    if len(buffer) >= self.buffer_size:
                        random.shuffle(buffer)
                        yield buffer.pop()
                else:
                    yield processed
            else:
                # print(f"DEBUG_ACTION: Skipped sample from {fp}")
                pass
        except Exception as e:
            logger.error(f"Error processing file {fp}: {e}")
            pass

    def __iter__(self):
        worker_info = get_worker_info()

        # Shard items (chunks or files) — fixed at init time, stable across loops
        rank_items = self.items[self.rank :: self.world_size]
        worker_items = (
            rank_items[worker_info.id :: worker_info.num_workers]
            if worker_info
            else rank_items
        )

        if not worker_items:
            return

        buffer = []
        files_processed_count = 0

        # ── INFINITE LOOP: workers never stop, dataset streams continuously ──
        while True:
            items_this_epoch = list(worker_items)
            if self.shuffle:
                random.shuffle(items_this_epoch)

            for item in items_this_epoch:
                files_to_process = []
                if self.mode == "chunks":
                    try:
                        all_chunk_files = sorted(
                            [
                                os.path.join(item, f)
                                for f in os.listdir(item)
                                if f.endswith(".parquet")
                            ]
                        )
                        files_to_process = []
                        for f in all_chunk_files:
                            h = zlib.adler32(os.path.basename(f).encode("utf-8")) % 100
                            if self.split == "train":
                                if h >= (self.val_ratio * 100):
                                    files_to_process.append(f)
                            elif self.split == "val":
                                if h < (self.val_ratio * 100):
                                    files_to_process.append(f)
                        if self.shuffle:
                            random.shuffle(files_to_process)
                    except Exception:
                        continue
                else:
                    files_to_process = [item]

                for fp in files_to_process:
                    files_processed_count += 1
                    if files_processed_count % 150 == 0:
                        try:
                            ctypes.CDLL("libc.so.6").malloc_trim(0)
                        except Exception:
                            pass

                    gen = self._process_parquet_file(fp, buffer)
                    for sample in gen:
                        yield sample

            # Flush remaining buffer at end of each epoch pass, then refill on next
            if buffer:
                random.shuffle(buffer)
                for s in buffer:
                    yield s
                buffer = []


class ProcessedWebDataset(IterableDataset):
    def __init__(
        self,
        root_dir,
        processor,
        max_seq_length=2048,
        urls=None,
        buffer_size=100,
        split="train",
        val_ratio=0.15,
    ):
        self.root_dir = root_dir
        self.processor = processor
        self.max_seq_length = max_seq_length
        self.buffer_size = buffer_size
        self.split = split
        self.val_ratio = val_ratio
        self.dataset_name = os.path.basename(root_dir)

        all_urls = urls or [
            f"file://{f}" for f in sorted(find_files_fast(root_dir, (".tar",)))
        ]

        # Filter URLs based on hashing the filename inside the URL
        self.urls = []
        for u in all_urls:
            # Extract filename from url (file:///path/to/foo.tar -> foo.tar)
            fname = os.path.basename(u.replace("file://", ""))
            h = zlib.adler32(fname.encode("utf-8")) % 100

            if self.split == "train":
                if h >= (self.val_ratio * 100):
                    self.urls.append(u)
            elif self.split == "val":
                if h < (self.val_ratio * 100):
                    self.urls.append(u)

        self.assistant_pattern = self.processor.tokenizer.encode(
            "<|im_start|>assistant", add_special_tokens=False
        ) + [198]

    def _process_sample(self, sample):
        try:
            image_bytes = None
            json_data = {}
            caption = ""

            for k, v in sample.items():
                lk = k.lower()

                # Helper to check base extension ignoring trailing _1, _2
                def check_ext(name, extensions):
                    if name in extensions:
                        return True
                    for ext in extensions:
                        if name.endswith(ext):
                            return True
                        # Allow _1, _2 suffixes
                        if "_1" in name and name.split("_1")[0].endswith(ext):
                            return True
                        if "_2" in name and name.split("_2")[0].endswith(ext):
                            return True
                        if "_3" in name and name.split("_3")[0].endswith(ext):
                            return True
                    return False

                is_image = check_ext(
                    lk, [".jpg", ".jpeg", ".png", ".webp", "jpg", "jpeg", "png", "webp"]
                )

                if is_image:
                    if not is_markup_data(v):
                        image_bytes = v

                elif check_ext(lk, [".json", "json"]):
                    try:
                        json_str = v.decode("utf-8")
                        json_data = json.loads(json_str)
                    except Exception:
                        pass
                elif check_ext(lk, [".txt", "txt"]):
                    try:
                        caption = v.decode("utf-8")
                    except Exception:
                        pass

            if not image_bytes:
                # logger.warning("No image bytes found")
                # STRICT MODE
                basename = sample.get("__key__", "unknown")
                if get_worker_info() is None or get_worker_info().id == 0:
                    logger.warning(
                        f"SKIP: {self.dataset_name} - {basename} (No Image Bytes)"
                    )
                return None

            # --- Text Logic ---
            conversation = []

            # Priority 1: Conversations (LLaVA/ShareGPT format)
            if "conversations" in json_data and isinstance(
                json_data["conversations"], list
            ):
                convs = json_data["conversations"]
                if convs and convs[0]["from"] == "human":
                    first_text = convs[0]["value"]
                    # Replace <image> token if present, or just prepend image
                    first_text = first_text.replace("<image>", "").strip()

                    # First message is User + Image
                    conversation.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": None},  # Placeholder
                                {"type": "text", "text": first_text},
                            ],
                        }
                    )

                    # Add subsequent turns
                    for turn in convs[1:]:
                        role = "assistant" if turn["from"] == "gpt" else "user"
                        conversation.append(
                            {
                                "role": role,
                                "content": [{"type": "text", "text": turn["value"]}],
                            }
                        )

            # Priority 2: Instruction / Output (Alpaca/Cambrian format)
            elif "instruction" in json_data and "output" in json_data:
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": None},
                            {"type": "text", "text": json_data["instruction"]},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": json_data["output"]}],
                    },
                ]

            # Priority 3: Caption keys
            else:
                cap = caption  # from txt
                if not cap:
                    cap = (
                        json_data.get("caption")
                        or json_data.get("text")
                        or json_data.get("description")
                    )

                if cap:
                    conversation = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": None},
                                {"type": "text", "text": "Describe this image."},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": cap}],
                        },
                    ]

            if not conversation:
                # if random.random() < 0.001:
                #     logger.warning(f"No text found. Keys: {list(json_data.keys())}")
                return None

            # --- Image Loading ---
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Resize to prevent token explosion (Qwen2-VL can generate 20k+ tokens for 4K images)
            # Limit max dimension to 512 (approx 1024 tokens max) or 336 (approx 256 tokens)
            # Using 336 for consistency with Parquet loader
            w, h = image.size
            if max(w, h) > 336:
                image.thumbnail((336, 336), Image.Resampling.LANCZOS)

            # Assign image to first user message
            if conversation and conversation[0]["role"] == "user":
                # Find the image content placeholder
                for part in conversation[0]["content"]:
                    if part["type"] == "image":
                        part["image"] = image
                        break

            # FORCE VIDEO MODE FOR WEB DATA -> CHANGED TO FALSE
            is_video_mode = False

            text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )

            # Manual patch for Qwen3-VL
            if (
                not is_video_mode
                and "<|image_pad|>" not in text
                and "<|vision_start|>" not in text
            ):
                text = "<|vision_start|><|image_pad|><|vision_end|>" + text

            inputs = self.processor(
                text=[text],
                images=[image],  # List of PIL images
                padding="max_length",
                truncation=False,  # Disable auto-truncation to prevent image token mismatch
                max_length=self.max_seq_length,
                return_tensors="pt",
            )

            ids = inputs["input_ids"][0]

            # Manual Truncation
            if len(ids) > self.max_seq_length:
                ids = ids[: self.max_seq_length]
                # Update attention mask if present
                if "attention_mask" in inputs:
                    inputs["attention_mask"] = inputs["attention_mask"][
                        :, : self.max_seq_length
                    ]

            labels = ids.clone()

            idx = get_assistant_mask_index(ids, self.assistant_pattern)
            if idx != -1:
                labels[:idx] = -100
            else:
                labels[: len(labels) // 2] = -100

            try:
                labels[inputs["attention_mask"][0] == 0] = -100
            except Exception as e:
                pass

            # Safe access to pixel_values
            # CRITICAL FIX: Do NOT merge them. Keep distinct for Qwen3-VL to match tokens.
            res = {
                "input_ids": ids,
                "attention_mask": inputs["attention_mask"][0],
                "labels": labels,
            }

            if "pixel_values" in inputs:
                res["pixel_values"] = inputs["pixel_values"]
            if "pixel_values_videos" in inputs:
                res["pixel_values_videos"] = inputs["pixel_values_videos"]

            if "image_grid_thw" in inputs:
                res["image_grid_thw"] = inputs["image_grid_thw"]
            if "video_grid_thw" in inputs:
                res["video_grid_thw"] = inputs["video_grid_thw"]

            return res

        except Exception as e:
            # logger.error(f"WebDataset processing error: {e}")
            # print(f"DEBUG_ERROR: WebDataset processing error: {e}")
            import traceback

            traceback.print_exc()
            return None

    def __iter__(self):
        worker_info = get_worker_info()
        urls = (
            self.urls[worker_info.id :: worker_info.num_workers]
            if worker_info
            else self.urls
        )
        if not urls:
            return
        random.shuffle(urls)

        for url in urls:
            # logger.info(f"Processing webdataset url: {url}")
            try:
                # Use DataPipeline to explicitly define the pipeline without implicit worker splitting
                # We have already assigned this specific URL to this specific worker.
                dataset = wds.DataPipeline(
                    wds.SimpleShardList([url]),
                    wds.tarfile_to_samples(),
                )

                for sample in dataset:
                    try:
                        # sample is a dict like {'__key__': '...', 'jpg.jpg': bytes, 'json': bytes}
                        # We pass it to _process_sample which we updated to handle extensions
                        proc = self._process_sample(sample)
                        if proc:
                            yield proc
                    except Exception as e:
                        # print(f"DEBUG_ERROR: Sample processing failed: {e}")
                        continue
            except Exception as e:
                # print(f"DEBUG_ERROR: Failed to open webdataset {url}: {e}")
                continue


class MixedProcessedDataset(IterableDataset):
    def __init__(self, datasets, weights):
        self.datasets = datasets
        self.weights = weights

    def __iter__(self):
        # Each sub-dataset is now an infinite iterator (loops its own files forever),
        # so StopIteration should never occur in normal operation. We keep a restart
        # fallback here for safety (e.g. empty val splits).
        iterators = [iter(ds) for ds in self.datasets]
        active = list(range(len(self.datasets)))
        count = 0
        start_time = time.time()
        worker_info = get_worker_info()
        wid = worker_info.id if worker_info else 0

        while True:  # Infinite — training loop controls termination via global_step
            if not active:
                # All sub-iterators exhausted (e.g. tiny val set). Restart them.
                iterators = [iter(ds) for ds in self.datasets]
                active = list(range(len(self.datasets)))
                if not active:
                    break

            cw = [self.weights[i] for i in active]
            sw = sum(cw)
            if sw == 0:
                break

            idx = random.choices(range(len(active)), weights=cw, k=1)[0]
            gid = active[idx]
            try:
                sample = next(iterators[gid])
                if sample is None:
                    continue
                logger.debug(f"MIXED_PICK: {self.datasets[gid].dataset_name}")
                count += 1
                if count % 100 == 0:
                    delta = time.time() - start_time
                    logger.debug(
                        f"Worker {wid}: {count} samples ({count / delta:.2f} s/s)"
                    )
                yield sample
            except StopIteration:
                # Sub-iterator finished — restart it instead of dropping it
                iterators[gid] = iter(self.datasets[gid])


class ShuffleDataset(IterableDataset):
    def __init__(self, dataset, buffer_size=100):
        self.dataset = dataset
        self.buffer_size = buffer_size

    def __iter__(self):
        buffer = []
        for item in self.dataset:
            buffer.append(item)
            if len(buffer) >= self.buffer_size:
                idx = random.randint(0, len(buffer) - 1)
                yield buffer[idx]
                buffer[idx] = buffer[-1]
                buffer.pop()

        # Flush buffer
        while buffer:
            idx = random.randint(0, len(buffer) - 1)
            yield buffer[idx]
            buffer[idx] = buffer[-1]
            buffer.pop()


def create_dummy_batch():
    """Creates a dummy batch to prevent DDP crashes on empty data."""
    # Uses standard Qwen pad token (151643) or 0
    return {
        "input_ids": torch.tensor([[151643]], dtype=torch.long),
        "attention_mask": torch.tensor([[0]], dtype=torch.long),
        "labels": torch.tensor([[-100]], dtype=torch.long),
    }


def collate_processed_batch(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        print(
            "WARNING: Empty batch detected in collate_fn! Returning dummy batch to maintain DDP sync.",
            flush=True,
        )
        return create_dummy_batch()

    res = {}
    # Fixed-size tensors use stack
    for k in ["input_ids", "attention_mask", "labels"]:
        res[k] = torch.stack([b[k] for b in batch])

    # --- MODIFIED BY OPENCODE: Collate continuous actions ---
    if any("continuous_actions" in b for b in batch):
        actions = []
        for b in batch:
            if "continuous_actions" in b:
                actions.append(b["continuous_actions"])
            else:
                # If missing, pad with zeros (or handle gracefully in train loop)
                # Assuming chunk_size=30 and action_dim=14
                actions.append(torch.zeros(30, 14, dtype=torch.float32))
        res["continuous_actions"] = torch.stack(actions)
    # --------------------------------------------------------

    # Variable-resolution tensors MUST use cat for Qwen2-VL/Qwen3-VL
    # We must handle both image and video keys separately

    if any("pixel_values" in b for b in batch):
        pvs = [b["pixel_values"] for b in batch if "pixel_values" in b]
        if pvs:
            res["pixel_values"] = torch.cat(pvs, dim=0)

    if any("pixel_values_videos" in b for b in batch):
        pvvs = [b["pixel_values_videos"] for b in batch if "pixel_values_videos" in b]
        if pvvs:
            res["pixel_values_videos"] = torch.cat(pvvs, dim=0)

    if any("image_grid_thw" in b for b in batch):
        grids = [b["image_grid_thw"] for b in batch if "image_grid_thw" in b]
        if grids:
            res["image_grid_thw"] = torch.cat(grids, dim=0)

    if any("video_grid_thw" in b for b in batch):
        vgrids = [b["video_grid_thw"] for b in batch if "video_grid_thw" in b]
        if vgrids:
            res["video_grid_thw"] = torch.cat(vgrids, dim=0)

    # --- MODIFIED BY OPENCODE: Collate mm_token_type_ids for Qwen3-VL ---
    if any("mm_token_type_ids" in b for b in batch):
        res["mm_token_type_ids"] = torch.stack(
            [b["mm_token_type_ids"] for b in batch if "mm_token_type_ids" in b]
        )
    # ------------------------------------------------------------------

    # FINAL SAFETY CHECK
    # Check if at least one type of visual input exists (unless text-only is allowed, but here we expect visual)
    if "pixel_values" not in res and "pixel_values_videos" not in res:
        # It's possible for text-only batches, but our pipeline is vision-heavy.
        # pass
        pass

    return res


def create_processed_dataloader(
    base_path,
    processor,
    action_processor=None,
    batch_size=16,
    num_workers=16,
    frames_per_episode=1,
    max_seq_length=2048,
    rank=0,
    world_size=1,
    buffer_size=100,
    chunk_size=30,
    split="train",
    val_ratio=0.15,
    start_episode=None,
    end_episode=None,
):
    all_ds, all_ws = [], []
    # --- MODIFIED BY OPENCODE: Updated dataset distribution ---
    # PREVIOUS CONFIGURATION:
    # CAT_WEIGHTS = {
    #     "Dataset_Action": 0.20,
    #     "Dataset_Subtask": 0.35,
    #     "Dataset_web": 0.45,
    # }
    #
    # NEW CONFIGURATION:
    CAT_WEIGHTS = {
        "Dataset_Action": 0.15,
        "Dataset_Subtask": 0.45,
        "Dataset_web": 0.40,
    }
    # ----------------------------------------------------------

    # Specific dataset weights within each category
    # Normalized automatically if some datasets are missing from disk
    ACTION_WEIGHTS = {
        "Droid": 0.7,
        "Bridge": 0.1,
        "Stanford_hydra": 0.1,
        "VIOLA": 0.05,
        "Fanuc": 0.05,
        # Action-expert fine-tuning dataset (symlinked under Dataset_Action/)
        "Robotwin": 1.0,
    }

    SUBTASK_WEIGHTS = {
        "Cobot_magic_dataset": 0.30,
        "RMC_Aida_Dataset": 0.25,
        "RoboTwin": 0.30,
        "R1_Lite_Dataset": 0.03,
        "Multi_object_manipulation_assembly": 0.02,
        "Split_aloha_dataset": 0.10,
    }

    WEB_WEIGHTS = {
        "Cambrian_Dataset": 0.60,
        "Capsfusion_Dataset": 0.10,
        "Pixmo_Dataset_2_caption": 0.09,
        "Vqa_Dataset": 0.10,
        "openimages_Dataset": 0.11,
    }

    # Map category folder names to their weight dicts
    CAT_TO_SUB_WEIGHTS = {
        "Dataset_Action": ACTION_WEIGHTS,
        "Dataset_Subtask": SUBTASK_WEIGHTS,
        "Dataset_web": WEB_WEIGHTS,
    }

    if rank == 0:
        logger.info(f"Initializing dataset discovery for split: {split}")

    # --- MODIFIED BY OPENCODE: Support direct dataset path ---
    if os.path.exists(os.path.join(base_path, "data")) and os.path.exists(
        os.path.join(base_path, "metadata.json")
    ):
        if rank == 0:
            logger.info(
                f"Direct dataset structure detected at {base_path}. Using as single Action dataset."
            )
        # Detect type based on name or default to action
        ds_type = "action"
        all_ds.append(
            ProcessedIterableDataset(
                base_path,
                processor,
                action_processor=action_processor,
                shuffle=(split == "train"),
                buffer_size=buffer_size,
                frames_per_episode=frames_per_episode,
                max_seq_length=max_seq_length,
                rank=rank,
                world_size=world_size,
                chunk_size=chunk_size,
                dataset_type=ds_type,
                split=split,
                val_ratio=val_ratio,
                start_episode=start_episode,
                end_episode=end_episode,
            )
        )
        all_ws.append(1.0)
    # ---------------------------------------------------------
    else:
        # ORIGINAL MULTI-DATASET LOGIC
        for cat, cat_weight in CAT_WEIGHTS.items():
            if cat_weight <= 0:
                continue

            cat_dir = os.path.join(base_path, cat)
            if not os.path.exists(cat_dir):
                if rank == 0:
                    logger.warning(
                        f"Category directory not found: {cat_dir} (skipping)"
                    )
                continue

            valid_datasets = []
            found_weights = []

            for n in sorted(os.listdir(cat_dir)):
                d_path = os.path.join(cat_dir, n)
                if not os.path.isdir(d_path):
                    continue

                if cat == "Dataset_web" and d_path.endswith("_Dataset"):
                    # Processed Webdataset (Open-Ended / VQA)
                    valid_datasets.append((n, d_path))
                    found_weights.append(cat_weight)
                elif d_path.endswith("_Dataset"):
                    valid_datasets.append((n, d_path))
                    found_weights.append(cat_weight)
                else:
                    pass

            if not valid_datasets:
                if rank == 0:
                    logger.warning(
                        f"No valid datasets found for category {cat_dir} based on weight map."
                    )
                continue

            # Normalize weights for found datasets
            total_found_weight = sum(found_weights)
            if total_found_weight <= 0:
                continue

            # Scale factor to ensure this category gets its full CAT_WEIGHT
            scale_factor = cat_weight / total_found_weight

            for (name, path), raw_weight in zip(valid_datasets, found_weights):
                final_weight = raw_weight * scale_factor
                if rank == 0:
                    logger.info(
                        f"Processing dataset: {name} (Weight: {final_weight:.4f})"
                    )

                if cat_dir == "Dataset_web":
                    all_ds.append(
                        ProcessedWebDataset(
                            path,
                            processor,
                            max_seq_length=max_seq_length,
                            buffer_size=buffer_size,
                            split=split,
                            val_ratio=val_ratio,
                        )
                    )
                else:
                    all_ds.append(
                        ProcessedIterableDataset(
                            path,
                            processor,
                            action_processor=action_processor,
                            shuffle=(split == "train"),
                            buffer_size=buffer_size,
                            frames_per_episode=frames_per_episode,
                            max_seq_length=max_seq_length,
                            rank=rank,
                            world_size=world_size,
                            chunk_size=chunk_size,
                            dataset_type="action"
                            if cat == "Dataset_Action"
                            else "subtask",
                            split=split,
                            val_ratio=val_ratio,
                            start_episode=start_episode,
                            end_episode=end_episode,
                        )
                    )
                all_ws.append(final_weight)
            else:
                if os.path.exists(os.path.join(path, "data")):
                    ds_type = "action" if "Action" in cat_dir else "subtask"
                    all_ds.append(
                        ProcessedIterableDataset(
                            path,
                            processor,
                            action_processor,
                            frames_per_episode=frames_per_episode,
                            max_seq_length=max_seq_length,
                            rank=rank,
                            world_size=world_size,
                            buffer_size=1,  # Force minimal buffer for sub-datasets (Central Shuffle handles mixing)
                            chunk_size=chunk_size,
                            dataset_type=ds_type,
                            split=split,
                            val_ratio=val_ratio,
                        )
                    )
                    all_ws.append(final_weight)

    if not all_ds:
        logger.warning(f"No valid datasets found in {base_path} for split {split}")
        return None

    # Wrap the mixed dataset with a centralized shuffle buffer
    mixed_ds = MixedProcessedDataset(all_ds, all_ws)
    final_ds = ShuffleDataset(mixed_ds, buffer_size=buffer_size)

    return DataLoader(
        final_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=True if num_workers > 0 else False,
        collate_fn=collate_processed_batch,
    )
