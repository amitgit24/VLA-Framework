"""
KI (Knowledge Insulation) Training Dataset
===========================================
Provides three dataset types for KI training. The only difference at the
dataset level vs joint_dataset.py is naming (ki_collate_fn / build_full_training_datasets)
so ki_trainer.py can import them independently.

  Type A  (KISubtaskDataset)  — Dataset_Subtask
          Sequence: [PREFIX][subtask_text]<|im_end|>
          CE loss : subtask_text + <|im_end|>
          FM loss : delta+absolute trajectory (arm dims: action[t+1+i]-obs_state[t],
                    gripper dims: absolute action[t+1+i]), z-scored per (timestep, dim)

  Type B  (KIActionDataset)   — Dataset_Action
          Sequence: [PREFIX]<|im_end|>
          CE loss : none (labels masked)
          FM loss : delta+absolute trajectory (same convention as Type A)

  Type C  (KIWebDataset)      — Dataset_Web
          Sequence: [PREFIX][answer_tokens]
          CE loss : answer_tokens only
          FM loss : none (has_action=False)

FM targets use delta+absolute z-scored representation (arm dims: delta relative
to obs_state[t]; gripper: absolute) with per-(timestep,dim) stats from
norm_stats_delta/{delta_mu,delta_sigma}.npy.

Stop-gradient (the core KI difference) is applied in the MODEL, not here.
"""

import os
import ast
import gc
import json
import math
import random
import logging
import zlib
import collections
import ctypes
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
import pandas as pd
from PIL import Image, ImageFile

try:
    Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except (AttributeError, ImportError):
    pass

from torchvision import transforms

from transformers import AutoProcessor

try:
    import decord
    from decord import VideoReader

    decord.bridge.set_bridge("native")
    _DECORD_AVAILABLE = True
except ImportError:
    _DECORD_AVAILABLE = False

from src.data._web_helpers import (
    WEB_CHILD_WEIGHTS,
    build_web_conversation,
    extract_sample_payload,
    find_tar_shards,
    iter_tar_grouped_samples,
    load_image_from_bytes,
)
# Canonical gripper convention: 0 = CLOSED, 1 = OPEN. Cobot/Split_aloha ship
# with 1 = closed/0 = open and Split_aloha's `action` column is 26-dim (we
# instead source 14-dim trajectories from `observation.state`). All this is
# handled by the helper below — runtime, Cholesky generator, and FAST trainer
# share it so they cannot drift out of sync.
from src.data._gripper_convention import (
    action_column_name,
    canonicalise,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers (identical to joint_dataset.py)
# ---------------------------------------------------------------------------

def _find_files(directory: str, ext: Tuple[str, ...]) -> List[str]:
    matches = []
    if not os.path.exists(directory):
        return matches
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(ext):
                matches.append(os.path.join(root, f))
    return sorted(matches)


def _augment_image(img: Image.Image, cam_name: Optional[str] = None) -> Image.Image:
    """Apply augmentation to a PIL image, keeping original size."""
    orig_size = img.size
    transforms_list = [
        transforms.RandomResizedCrop(size=(orig_size[1], orig_size[0]),
                                     scale=(0.95, 1.0), ratio=(1.0, 1.0),
                                     antialias=True),
    ]
    
    # Do not apply rotation to wrist cameras (breaks eye-in-hand spatial calibration)
    if cam_name is None or "wrist" not in cam_name.lower():
        transforms_list.append(transforms.RandomRotation(degrees=5))
        
    transforms_list.append(transforms.ToPILImage())
    
    aug = transforms.Compose(transforms_list)
    tensor = transforms.ToTensor()(img)
    return aug(tensor)


# ---------------------------------------------------------------------------
# Base Dataset
# ---------------------------------------------------------------------------

class _BaseKIDataset(IterableDataset):
    """
    Shared infrastructure for KI training datasets.
    Identical to _BaseJointDataset except class name.
    Action normalization uses absolute joint angles via dataset_stats.json.
    """

    def __init__(
        self,
        root_dir: str,
        processor,
        fast_tokenizer=None,
        shuffle: bool = True,
        buffer_size: int = 100,
        max_seq_length: int = 2048,
        chunk_size: int = 30,
        rank: int = 0,
        world_size: int = 1,
        split: str = "train",
        val_ratio: float = 0.05,
        media_type: str = "image",
        use_image_augmentation: bool = False,
        # [SHORT-RUN] Configurable stats subdir so a subset-specific Cholesky can
        # be used without overwriting the full-training norm_stats_delta/ files.
        # Full training: leave as default "norm_stats_delta".
        # Short run: set to "norm_stats_delta_shortrun" via NORM_STATS_SUBDIR env.
        norm_stats_subdir: str = "norm_stats_delta",
        qwen_vocab_size: int = 151936,
        embodiment_id: int = 0,
        start_episode: Optional[int] = None,
        end_episode: Optional[int] = None,
    ):
        self.root_dir = root_dir
        self.processor = processor
        self.fast_tokenizer = fast_tokenizer
        self.embodiment_id = int(embodiment_id)
        self.shuffle = shuffle
        self.buffer_size = min(buffer_size, 200)
        self.max_seq_length = max_seq_length
        self.chunk_size = chunk_size
        self.rank = rank
        self.world_size = world_size
        self.split = split
        self.val_ratio = val_ratio
        self.media_type = media_type
        self.use_image_augmentation = use_image_augmentation
        self.norm_stats_subdir = norm_stats_subdir
        self.qwen_vocab_size = qwen_vocab_size
        self.start_episode = start_episode
        self.end_episode = end_episode

        self.dataset_name = os.path.basename(root_dir)

        if self.media_type == "video" and self.dataset_name == "Robotwin":
            logger.warning(
                f"[{self.dataset_name}] R↔B channel correction ENABLED for video frames "
                "(processed videos have swapped channels vs raw data)."
            )
        elif self.media_type == "video":
            logger.warning(
                f"[{self.dataset_name}] R↔B channel correction NOT applied "
                "(only enabled for dataset_name='Robotwin'). "
                "If this dataset has swapped channels, add it to the correction list."
            )

        self.data_dir = os.path.join(root_dir, "data")
        self.images_dir = os.path.join(root_dir, "images")
        # "videos/" holds the original BGR-swapped Robotwin frames. The in-code
        # R↔B swap at _load_images() (arr[:, :, [2, 1, 0]]) corrects them at
        # load time. "videos_2/" is a pre-corrected copy produced by
        # convert_videos_rb_swap.sh — do NOT switch to it without also removing
        # the swap at line ~539, or every Robotwin frame will be double-swapped.
        self.videos_dir = os.path.join(root_dir, "videos")

        # LeRobot task map: meta/tasks.jsonl → {task_index: instruction}. In the
        # LeRobot format the instruction lives here, not as a flat parquet column.
        self.task_map = self._load_task_map()

        self._df_cache: collections.OrderedDict = collections.OrderedDict()
        self._df_cache_maxsize = 50

        # Load absolute-position normalization stats (p01/p99 per dimension).
        # These are still used by the FAST tokenizer encoding path (which the
        # user is optimizing for delta separately) and by the gripper min/max
        # legacy fallback. Action trajectory itself uses delta_mu/delta_sigma
        # below.
        self.dataset_stats = self._load_json(os.path.join(root_dir, "dataset_stats.json"))

        # Normalize nested format
        top_keys = set(self.dataset_stats.keys()) if self.dataset_stats else set()
        if top_keys and top_keys.issubset({"state", "action", "p01", "p99"}):
            self.dataset_stats = {self.dataset_name: self.dataset_stats}

        # Re-key any entry whose key matches dataset_name case-insensitively so
        # that lookups via self.dataset_name always work regardless of JSON casing.
        if self.dataset_stats:
            name_lower = self.dataset_name.lower()
            for k in list(self.dataset_stats.keys()):
                if k != self.dataset_name and k.lower() == name_lower:
                    self.dataset_stats[self.dataset_name] = self.dataset_stats.pop(k)
                    break

        # Delta normalization stats (per (t, d) z-score) — match KI / behavior-1k
        # convention. Computed by tools/correlation_analysis/compute_per_embodiment_cholesky.py
        # and saved at <root_dir>/norm_stats_delta/{delta_mu,delta_sigma}.npy.
        # delta_mask (True = arm dim trained on action_t+1+i - state_t,
        #             False = gripper dim trained on absolute action_t+1+i).
        self.delta_mask = np.array(
            [True] * 6 + [False] + [True] * 6 + [False], dtype=bool
        )
        self.delta_mu = None     # [chunk_size, 14] float32
        self.delta_sigma = None  # [chunk_size, 14] float32

        if not isinstance(self, KIWebDataset):
            delta_dir = os.path.join(root_dir, self.norm_stats_subdir)  # [SHORT-RUN] subdir override
            mu_path = os.path.join(delta_dir, "delta_mu.npy")
            sigma_path = os.path.join(delta_dir, "delta_sigma.npy")
            if os.path.exists(mu_path) and os.path.exists(sigma_path):
                try:
                    self.delta_mu = np.load(mu_path).astype(np.float32)
                    self.delta_sigma = np.maximum(
                        np.load(sigma_path).astype(np.float32), 1e-6
                    )
                    if self.delta_mu.shape[0] < self.chunk_size:
                        raise RuntimeError(
                            f"[{self.dataset_name}] delta_mu has only "
                            f"{self.delta_mu.shape[0]} timesteps; expected ≥{self.chunk_size}. "
                            f"Re-run tools/correlation_analysis/compute_per_embodiment_cholesky.py "
                            f"with chunk_size≥{self.chunk_size}."
                        )
                except RuntimeError:
                    raise  # re-raise the shape check above
                except Exception as e:
                    raise RuntimeError(
                        f"[{self.dataset_name}] Failed to load delta_mu/sigma from "
                        f"{delta_dir}: {e}. "
                        f"Run tools/correlation_analysis/compute_per_embodiment_cholesky.py "
                        f"to generate them."
                    ) from e
            else:
                raise RuntimeError(
                    f"[{self.dataset_name}] FM normalization stats not found: "
                    f"{mu_path} / {sigma_path} do not exist. "
                    f"Run tools/correlation_analysis/compute_per_embodiment_cholesky.py first. "
                    f"Per-chunk z-scoring is NOT a valid fallback for robotic actions."
                )

        self.available_cameras = self._discover_cameras()
        self.items = self._discover_files()

        self.assistant_pattern = self.processor.tokenizer.encode(
            "<|im_start|>assistant", add_special_tokens=False
        ) + [198]  # 198 = '\n'

        self.pad_token_id = (
            self.processor.tokenizer.pad_token_id
            or self.processor.tokenizer.eos_token_id
        )
        self.im_end_id = self.processor.tokenizer.encode(
            "<|im_end|>", add_special_tokens=False
        )[-1]
        self.newline_id = 198  # '\n'

        if use_image_augmentation:
            logger.info(f"[{self.dataset_name}] Image augmentation ENABLED.")

    # ------------------------------------------------------------------
    # Init helpers
    # ------------------------------------------------------------------

    def _load_json(self, path: str) -> dict:
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load {path}: {e}")
        return {}

    def _load_task_map(self) -> dict:
        """Read meta/tasks.jsonl → {task_index: instruction}. Empty if absent."""
        task_map: dict = {}
        path = os.path.join(self.root_dir, "meta", "tasks.jsonl")
        if os.path.exists(path):
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    task_map[int(rec["task_index"])] = rec["task"]
        return task_map

    def _resolve_instruction(self, frame_data: dict) -> str:
        """Instruction from the flat column if present, else via LeRobot task_index."""
        instr = frame_data.get("instruction")
        if isinstance(instr, (list, np.ndarray)):
            instr = instr[0] if len(instr) > 0 else None
        if instr is not None and str(instr).strip():
            return str(instr)
        ti = frame_data.get("task_index")
        if ti is not None and self.task_map:
            try:
                return self.task_map.get(int(ti), "")
            except (TypeError, ValueError):
                pass
        return ""

    def _discover_cameras(self) -> List[str]:
        search_dir = self.images_dir if self.media_type == "image" else self.videos_dir
        valid_exts = (".jpg", ".png", ".jpeg") if self.media_type == "image" else (".mp4",)
        cameras = set()
        if not os.path.exists(search_dir):
            return []
        # Identify cameras by the "observation.images.*" path component, so both the
        # flat layout (<cam>/<chunk>/...) and the LeRobot layout (<chunk>/<cam>/...) work.
        for root, _, files in os.walk(search_dir):
            if any(f.lower().endswith(valid_exts) for f in files):
                rel = os.path.relpath(root, search_dir)
                for part in rel.split(os.sep):
                    if "observation.images" in part:
                        cameras.add(part)
        if not cameras:  # fallback: legacy top-level entries that contain media
            for entry in os.listdir(search_dir):
                ep = os.path.join(search_dir, entry)
                if os.path.isdir(ep):
                    for _r, _d, fs in os.walk(ep):
                        if any(f.lower().endswith(valid_exts) for f in fs):
                            cameras.add(entry)
                            break
        return sorted(cameras)

    def _discover_files(self) -> List[str]:
        if not os.path.exists(self.data_dir):
            return []
        all_files = []
        chunks = sorted(
            os.path.join(self.data_dir, d)
            for d in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, d)) and "chunk" in d
        )
        if chunks:
            for chunk in chunks:
                all_files.extend(_find_files(chunk, (".parquet",)))
        else:
            all_files = _find_files(self.data_dir, (".parquet",))

        result = []
        for f in sorted(all_files):
            try:
                ep_idx = int(os.path.basename(f).split("_")[1].split(".")[0])
                if self.start_episode is not None and ep_idx < self.start_episode:
                    continue
                if self.end_episode is not None and ep_idx > self.end_episode:
                    continue
            except Exception:
                pass

            h = zlib.adler32(os.path.basename(f).encode()) % 100
            if self.split == "train" and h >= int(self.val_ratio * 100):
                result.append(f)
            elif self.split == "val" and h < int(self.val_ratio * 100):
                result.append(f)
        return result

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _safe_parse(self, val):
        if val is None:
            return None
        if isinstance(val, (list, np.ndarray)):
            return np.array(val, dtype=np.float32) if len(val) > 0 else None
        if isinstance(val, str):
            try:
                return np.array(ast.literal_eval(val), dtype=np.float32)
            except Exception:
                pass
        return None

    def _normalize(self, data: np.ndarray, stats: dict, key: str) -> np.ndarray:
        if key not in stats or "p01" not in stats[key] or "p99" not in stats[key]:
            raise RuntimeError(
                f"[{self.dataset_name}] dataset_stats missing '{key}.p01/p99'. "
                f"State binning relies on these envelopes; refusing to silently bypass "
                f"normalization. Regenerate dataset_stats.json with absolute p01/p99."
            )
        p01 = np.array(stats[key]["p01"], dtype=np.float32)
        p99 = np.array(stats[key]["p99"], dtype=np.float32)
        if data.shape[-1] != p01.shape[0]:
            raise RuntimeError(
                f"[{self.dataset_name}] '{key}' stats dim {p01.shape[0]} != data dim "
                f"{data.shape[-1]}. dataset_stats.json is stale or for the wrong embodiment."
            )
        denom = p99 - p01
        denom[denom == 0] = 1.0
        return np.clip(2.0 * (data - p01) / denom - 1.0, -1.0, 1.0)

    def _state_to_str(self, state_data) -> str:
        try:
            s = np.array(state_data, dtype=np.float32)
            if s.size == 0:
                return ""
            s = self._normalize(s, self.dataset_stats.get(self.dataset_name, {}), "state")
            s = np.clip(s, -1.0, 1.0)
            bins = np.round((s + 1.0) / 2.0 * 255).astype(int)
            return " ".join(map(str, bins.tolist()))
        except RuntimeError:
            raise  # missing/mismatched state stats must not be silently swallowed
        except Exception:
            return ""

    def _compute_action_trajectory(self, action_chunk: list, state_ref: np.ndarray = None):
        """Convert raw action chunk to z-scored delta+absolute trajectory (chunk_size, 14).

        Convention (matches behavior-1k / KI delta recipe):
            state(t)        = state_ref if provided, else action_chunk[0]
            chunk_abs[i]    = action_chunk[1 + i]                   # i = 0..chunk_size-1
            target[i, d]    = chunk_abs[i, d] - state(t, d)         if delta_mask[d] (arm)
                            = chunk_abs[i, d]                        if not delta_mask[d] (gripper)

        state_ref should be observation.state[t] — the actual proprioception shown in the
        VLM prompt token. This keeps the delta base and the prompt state consistent so that
        denormalize_actions at inference adds back the right state value.
        If state_ref is None, falls back to action_chunk[0] (commanded action at t).

        Then z-score per (t, d) using self.delta_mu / self.delta_sigma loaded
        from <root>/norm_stats_delta/. If those are missing, falls back to
        per-chunk z-score (degraded — variance shifts step-to-step).

        Returns:
            (target_z, state_raw)
                target_z  : torch.FloatTensor [chunk_size, 14]
                state_raw : torch.FloatTensor [14]   (state(t) = state_ref if given,
                            else action_chunk[0]; needed at inference by
                            action_expert.denormalize_actions to add back on delta dims).
            or None on failure.
        """
        try:
            arr = np.array(action_chunk, dtype=np.float32)
            C = self.chunk_size
            if arr.shape[0] < C + 1 or arr.shape[-1] != 14:
                return None

            # Use observation.state as the delta reference so the prompt token and the
            # FM target share the same base. Fall back to action_chunk[0] only if
            # observation.state was not available for this frame.
            if state_ref is not None and state_ref.shape == (14,):
                state = state_ref.astype(np.float32)
            else:
                state = arr[0]                             # [14] commanded action at t

            chunk_abs = arr[1: 1 + C]                       # [C, 14]
            target = chunk_abs.copy()
            target[:, self.delta_mask] = chunk_abs[:, self.delta_mask] - state[None, self.delta_mask]
            # gripper dims left as absolute (target == chunk_abs there).

            if self.delta_mu is not None and self.delta_sigma is not None:
                mu = self.delta_mu[:C]                      # [C, 14]
                sd = self.delta_sigma[:C]
                target_z = (target - mu) / sd
            else:
                # This branch should never be reached — __init__ raises RuntimeError
                # if delta_mu/sigma are missing. Guard retained for defense-in-depth.
                raise RuntimeError(
                    f"[{self.dataset_name}] delta_mu/sigma are None at encode time. "
                    "Per-chunk z-scoring is mathematically invalid for robotic actions "
                    "(near-stationary chunks produce sigma≈1e-6, amplifying noise into "
                    "massive targets). Run compute_per_embodiment_cholesky.py first."
                )

            return torch.from_numpy(target_z.astype(np.float32)), torch.from_numpy(state.astype(np.float32))
        except RuntimeError:
            raise  # hard error — must not be silently swallowed
        except Exception:
            return None

    def _normalize_gripper(self, raw: np.ndarray, stats: dict, dim: int) -> np.ndarray:
        """Rescale a gripper dim to [-1, 1] using per-dataset action.min/max."""
        action_stats = stats.get("action", {})
        mn_arr = action_stats.get("min")
        mx_arr = action_stats.get("max")
        if mn_arr is not None and mx_arr is not None and dim < len(mn_arr):
            gmin = float(mn_arr[dim])
            gmax = float(mx_arr[dim])
            denom = gmax - gmin
            if denom > 0:
                return np.clip(2.0 * (raw - gmin) / denom - 1.0, -1.0, 1.0)
        return np.clip(raw * 2.0 - 1.0, -1.0, 1.0)

    @staticmethod
    def _is_degenerate_image(img: Image.Image, zero_thresh: float = 0.99, min_side: int = 32) -> bool:
        """Return True if the image is too small or nearly all-black.

        Catches both:
        - 1×1 / tiny corrupt images that cause 'channel dimension ambiguous' in Qwen3-VL
        - PIL 'recovery' of corrupt PNG/JPEG that decodes to silence
        """
        if img.width < min_side or img.height < min_side:
            return True
        try:
            import numpy as _np
            arr = _np.array(img)
            zero_frac = (arr == 0).all(axis=-1).mean()
            return float(zero_frac) >= zero_thresh
        except Exception:
            return False

    def _load_images(self, episode_stem: str, chunk_name: str, frame_idx: int) -> List[Image.Image]:
        images = []
        for cam in self.available_cameras:
            if self.media_type == "image":
                frame_filename = f"frame_{frame_idx:06d}.jpg"
                candidates = [
                    os.path.join(self.images_dir, cam, chunk_name, episode_stem, frame_filename),
                    os.path.join(self.images_dir, cam, episode_stem, frame_filename),
                ]
                for p in candidates:
                    if p and os.path.exists(p):
                        try:
                            # BUG FIX: call .load() to force eager pixel decode.
                            # Image.open() is lazy — corrupt files only raise
                            # inside the processor without this.
                            img = Image.open(p)
                            img.load()           # raises here on corrupt data
                            img = img.convert("RGB")
                            if self._is_degenerate_image(img):
                                print(
                                    f"[DEGENERATE IMAGE] dataset={self.dataset_name} cam={cam} "
                                    f"size={img.size} path={p}",
                                    flush=True,
                                )
                                logger.warning(
                                    f"[{self.dataset_name}] degenerate image skipped "
                                    f"(size={img.size}): {p}"
                                )
                                continue
                            images.append(img)
                            break
                        except Exception as _img_exc:
                            logger.warning(
                                f"[{self.dataset_name}] failed to load image {p}: {_img_exc}"
                            )
            elif self.media_type == "video" and _DECORD_AVAILABLE:
                mp4 = f"{episode_stem}.mp4"
                candidates = [
                    os.path.join(self.videos_dir, cam, chunk_name, mp4) if chunk_name else None,
                    os.path.join(self.videos_dir, cam, mp4),
                    os.path.join(self.videos_dir, chunk_name, cam, mp4) if chunk_name else None,
                ]
                for p in candidates:
                    if p and os.path.exists(p):
                        try:
                            vr = VideoReader(p)
                            f_idx = max(0, min(frame_idx, len(vr) - 1))
                            arr = vr[f_idx].asnumpy()
                            del vr
                            if self.dataset_name == "Robotwin":
                                arr = arr[:, :, [2, 1, 0]]
                            img = Image.fromarray(arr)
                            if max(img.size) > 336:
                                img.thumbnail((336, 336), Image.Resampling.LANCZOS)
                            if self._is_degenerate_image(img):
                                print(
                                    f"[DEGENERATE IMAGE] dataset={self.dataset_name} cam={cam} "
                                    f"size={img.size} path={p}:frame{f_idx}",
                                    flush=True,
                                )
                                logger.warning(
                                    f"[{self.dataset_name}] degenerate video frame skipped "
                                    f"(size={img.size}): {p}:frame{f_idx}"
                                )
                                continue
                            images.append(img)
                            break
                        except Exception as _vid_exc:
                            logger.warning(
                                f"[{self.dataset_name}] failed to load video frame {p}: {_vid_exc}"
                            )

        if not images:
            # ALL camera loads failed — warn loudly so corrupt episodes are visible
            # in training logs rather than silently poisoning the vision stream.
            logger.warning(
                f"[{self.dataset_name}] no valid images for episode '{episode_stem}' "
                f"frame={frame_idx} cameras={self.available_cameras}; "
                "substituting black fallback (this sample will have uninformative vision input)."
            )
            images.append(Image.new("RGB", (336, 336), color="black"))
        return images

    def _apply_augmentation(self, images: List[Image.Image]) -> List[Image.Image]:
        if not self.use_image_augmentation:
            return images
        
        # If we successfully loaded images for all cameras, zip them with their names
        # so _augment_image can skip rotation for wrist cameras.
        if len(images) == len(self.available_cameras):
            return [_augment_image(img, cam) for img, cam in zip(images, self.available_cameras)]
        else:
            return [_augment_image(img, None) for img in images]

    def _find_assistant_start(self, ids_list: list) -> int:
        pat = self.assistant_pattern
        pat_len = len(pat)
        for i in range(len(ids_list) - pat_len, -1, -1):
            if ids_list[i: i + pat_len] == pat:
                return i + pat_len
        return -1

    def _patch_vision_text(self, text: str, num_images: int, is_video: bool = False) -> str:
        if is_video:
            if "<|video_pad|>" not in text and "<|vision_start|>" not in text:
                prefix = "".join(["<|vision_start|><|video_pad|><|vision_end|>"] * num_images)
                return prefix + text
        else:
            if "<|image_pad|>" not in text and "<|vision_start|>" not in text:
                prefix = "".join(["<|vision_start|><|image_pad|><|vision_end|>"] * num_images)
                return prefix + text
        return text

    def _tokenize_prompt(self, text: str, images: List[Image.Image]) -> Optional[dict]:
        try:
            inputs = self.processor(
                text=[text],
                images=images,
                padding="max_length",
                truncation=False,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            return inputs
        except Exception as e:
            logger.warning(f"Tokenization failed: {e}")
            return None

    def _process_sample(self, frame_data: dict, images: List[Image.Image],
                        metadata: dict, action_chunk=None, state_data=None):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Parquet iteration
    # ------------------------------------------------------------------

    def _iter_parquet(self, fp: str, buffer: list):
        try:
            if fp in self._df_cache:
                self._df_cache.move_to_end(fp)
                df = self._df_cache[fp]
            else:
                df = pd.read_parquet(fp)
                self._df_cache[fp] = df
                self._df_cache.move_to_end(fp)
                while len(self._df_cache) > self._df_cache_maxsize:
                    self._df_cache.popitem(last=False)

            frames = df.to_dict(orient="records")
            if not frames:
                return

            parquet_basename = os.path.basename(fp)
            episode_stem = os.path.splitext(parquet_basename)[0]
            meta = {}

            rel = os.path.relpath(fp, self.data_dir)
            chunk_name = rel.split(os.sep)[0] if os.sep in rel else ""

            max_start = len(frames) - self.chunk_size - 1
            if max_start < 0:
                return

            start_t = random.randint(0, max_start)
            images = self._load_images(episode_stem, chunk_name, start_t)
            images = self._apply_augmentation(images)

            # Per-dataset action source: `action` for RoboTwin/Cobot, but
            # `observation.state` for Split_aloha (whose action col is 26-dim,
            # not the canonical 14). Then canonicalise gripper to 0=CLOSED/
            # 1=OPEN so all three datasets share one downstream convention.
            action_col = action_column_name(self.dataset_name)
            action_chunk = [
                canonicalise(self._safe_parse(f.get(action_col, [])), self.dataset_name)
                for f in frames[start_t: start_t + self.chunk_size + 1]
            ]
            action_chunk = [x for x in action_chunk if x is not None]

            # Pad short chunks by repeating the last valid action rather than discarding the sample.
            if 0 < len(action_chunk) < self.chunk_size + 1:
                logger.debug(
                    f"[{self.dataset_name}] padding action_chunk "
                    f"{len(action_chunk)} → {self.chunk_size + 1}"
                )
                while len(action_chunk) < self.chunk_size + 1:
                    action_chunk.append(action_chunk[-1])

            # [STATE-DISABLED] Proprioception state is intentionally NOT loaded
            # for this training run. Downstream consumers see state_data=None:
            #   * prompt-state binning path is skipped (no "state : ..." token)
            #   * _compute_action_trajectory falls back to action_chunk[0] as
            #     the FM delta-base (see full_training_dataset.py:_compute_action_trajectory)
            #   * current_state in the batch becomes that same fallback — only
            #     used at inference for denormalize_actions; training pops it.
            # Original loader (re-enable by uncommenting):
            # state_data = canonicalise(
            #     self._safe_parse(frame_t.get("observation.state", None)),
            #     self.dataset_name,
            # )
            frame_t = frames[start_t]
            state_data = None
            del frames

            if len(action_chunk) == self.chunk_size + 1:
                processed = self._process_sample(frame_t, images, meta,
                                                  action_chunk=action_chunk, state_data=state_data)
                if processed is not None:
                    if self.shuffle:
                        buffer.append(processed)
                        if len(buffer) >= self.buffer_size:
                            random.shuffle(buffer)
                            yield buffer.pop()
                    else:
                        yield processed

        except Exception as e:
            logger.error(f"Error processing {fp}: {e}")

    def __iter__(self):
        worker_info = get_worker_info()
        rank_items = self.items[self.rank:: self.world_size]
        items = rank_items[worker_info.id:: worker_info.num_workers] if worker_info else rank_items

        if not items:
            return

        buffer = []
        _files_processed = 0
        _libc = None
        while True:
            fp = random.choice(items)
            for item in self._iter_parquet(fp, buffer):
                yield item
            _files_processed += 1
            if _files_processed % 100 == 0:
                gc.collect()
                try:
                    if _libc is None:
                        _libc = ctypes.CDLL("libc.so.6")
                    _libc.malloc_trim(0)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Type A — Subtask Dataset
# ---------------------------------------------------------------------------

class KISubtaskDataset(_BaseKIDataset):
    """
    Type A: Dataset_Subtask
    VLM sequence: [PREFIX: vision + instruction + [Robot_subtask] + state]
    CE loss: subtask_text + <|im_end|> + FAST_tokens
    FM loss: absolute joint angle trajectory
    """

    def _process_sample(self, frame_data, images, metadata, action_chunk=None, state_data=None):
        try:
            instruction = self._resolve_instruction(frame_data)
            if not instruction:
                logger.warning(f"[{self.dataset_name}] no 'instruction' (flat column or tasks.jsonl) — using empty string")
            instruction = str(instruction)

            subtask = frame_data.get("subtask_annotation", "Execute the subtask.")
            if isinstance(subtask, (list, np.ndarray)):
                subtask = subtask[0] if len(subtask) > 0 else "Execute the subtask."
            subtask = str(subtask).strip()

            prompt_text = f"{instruction} [Robot_subtask]"

            # --- Continuous action trajectory for FM loss (delta z-scored) ---
            # Pass state_data (observation.state) so delta base and prompt state are consistent.
            state_np = np.array(state_data, dtype=np.float32) if state_data is not None else None
            traj_pair = self._compute_action_trajectory(action_chunk, state_ref=state_np) if action_chunk else None
            if traj_pair is None:
                return None
            action_traj, current_state = traj_pair  # [C, 14] z-scored, [14] obs state(t)

            # --- Build conversation: user prompt + assistant subtask ---
            user_content = [{"type": "image", "image": img} for img in images]
            user_content.append({"type": "text", "text": prompt_text})

            conversation = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": subtask},
            ]
            text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
            text = self._patch_vision_text(text, len(images))

            inputs = self._tokenize_prompt(text, images)
            if inputs is None:
                return None

            prefix_ids = inputs["input_ids"][0]
            prefix_mask = inputs["attention_mask"][0]
            real_len = prefix_mask.sum().item()

            assert real_len >= 2
            assert prefix_ids[real_len - 2].item() == self.im_end_id, (
                f"expected <|im_end|> at real_len-2, got {prefix_ids[real_len - 2].item()}"
            )
            strip = 2 if prefix_ids[real_len - 1].item() == self.newline_id else 1
            prefix_trim = prefix_ids[: real_len - strip]

            tail = torch.tensor(
                [self.im_end_id, self.newline_id] if strip == 2 else [self.im_end_id],
                dtype=torch.long,
            )
            combined_ids = torch.cat([prefix_trim, tail])

            mm_token_type_ids = None
            if "mm_token_type_ids" in inputs:
                mm_ids = inputs["mm_token_type_ids"][0][: real_len - strip]
                mm_tail = torch.zeros(tail.size(0), dtype=torch.long)
                combined_mm = torch.cat([mm_ids, mm_tail])

            total_len = len(combined_ids)
            pad_len = self.max_seq_length - total_len
            if pad_len > 0:
                pad = torch.full((pad_len,), self.pad_token_id, dtype=torch.long)
                combined_ids = torch.cat([combined_ids, pad])
                if "mm_token_type_ids" in inputs:
                    mm_pad = torch.zeros(pad_len, dtype=torch.long)
                    combined_mm = torch.cat([combined_mm, mm_pad])
            
            if "mm_token_type_ids" in inputs:
                mm_token_type_ids = combined_mm

            att_mask = torch.cat([
                torch.ones(total_len, dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])

            labels = combined_ids.clone()
            ids_list = combined_ids.tolist()
            asst_start = self._find_assistant_start(ids_list)
            if asst_start > 0:
                labels[:asst_start] = -100
            else:
                labels[:prefix_trim.size(0)] = -100
            labels[total_len:] = -100

            res = {
                "input_ids": combined_ids,
                "attention_mask": att_mask,
                "labels": labels,
                "action_trajectory": action_traj,
                "has_action": True,
                "embodiment_id": self.embodiment_id,
                "current_state": current_state,
            }

            if "pixel_values" in inputs:
                res["pixel_values"] = inputs["pixel_values"]
            if "image_grid_thw" in inputs:
                res["image_grid_thw"] = inputs["image_grid_thw"]
            if mm_token_type_ids is not None:
                res["mm_token_type_ids"] = mm_token_type_ids

            return res

        except Exception as e:
            logger.error(f"KISubtaskDataset._process_sample error: {e}")
            return None


# ---------------------------------------------------------------------------
# Type B — Action Dataset
# ---------------------------------------------------------------------------

class KIActionDataset(_BaseKIDataset):
    """
    Type B: Dataset_Action
    VLM sequence: [PREFIX: vision + instruction + state + [Robot_action]]
    CE loss: trailing <|im_end|>
    FM loss: absolute joint angle trajectory
    """

    def _process_sample(self, frame_data, images, metadata, action_chunk=None, state_data=None):
        try:
            instruction = self._resolve_instruction(frame_data)
            if not instruction:
                logger.warning(f"[{self.dataset_name}] no 'instruction' (flat column or tasks.jsonl) — using empty string")
            instruction = str(instruction)

            prompt_text = f"{instruction} [Robot_action]"

            # --- Continuous action trajectory for FM loss (delta z-scored) ---
            # Pass state_data (observation.state) so delta base and prompt state are consistent.
            state_np = np.array(state_data, dtype=np.float32) if state_data is not None else None
            traj_pair = self._compute_action_trajectory(action_chunk, state_ref=state_np) if action_chunk else None
            if traj_pair is None:
                return None
            action_traj, current_state = traj_pair  # [C, 14] z-scored, [14] obs state(t)

            # --- Build conversation (generation prompt) ---
            user_content = [{"type": "image", "image": img} for img in images]
            user_content.append({"type": "text", "text": prompt_text})
            conversation = [{"role": "user", "content": user_content}]

            text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            text = self._patch_vision_text(text, len(images))

            inputs = self._tokenize_prompt(text, images)
            if inputs is None:
                return None

            prefix_ids = inputs["input_ids"][0]
            prefix_mask = inputs["attention_mask"][0]
            real_len = prefix_mask.sum().item()
            prefix_trim = prefix_ids[:real_len]

            tail = torch.tensor([self.im_end_id, self.newline_id], dtype=torch.long)
            combined_ids = torch.cat([prefix_trim, tail])

            mm_token_type_ids = None
            if "mm_token_type_ids" in inputs:
                mm_ids = inputs["mm_token_type_ids"][0][:real_len]
                mm_tail = torch.zeros(tail.size(0), dtype=torch.long)
                combined_mm = torch.cat([mm_ids, mm_tail])

            total_len = len(combined_ids)
            pad_len = self.max_seq_length - total_len
            if pad_len > 0:
                pad = torch.full((pad_len,), self.pad_token_id, dtype=torch.long)
                combined_ids = torch.cat([combined_ids, pad])
                if "mm_token_type_ids" in inputs:
                    mm_pad = torch.zeros(pad_len, dtype=torch.long)
                    combined_mm = torch.cat([combined_mm, mm_pad])
            
            if "mm_token_type_ids" in inputs:
                mm_token_type_ids = combined_mm

            att_mask = torch.cat([
                torch.ones(total_len, dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])

            labels = combined_ids.clone()
            ids_list = combined_ids.tolist()
            asst_start = self._find_assistant_start(ids_list)
            if asst_start > 0:
                labels[:asst_start] = -100
            else:
                labels[:real_len] = -100
            labels[total_len:] = -100

            res = {
                "input_ids": combined_ids,
                "attention_mask": att_mask,
                "labels": labels,
                "action_trajectory": action_traj,
                "has_action": True,
                "embodiment_id": self.embodiment_id,
                "current_state": current_state,
            }

            if "pixel_values" in inputs:
                res["pixel_values"] = inputs["pixel_values"]
            if "image_grid_thw" in inputs:
                res["image_grid_thw"] = inputs["image_grid_thw"]
            if mm_token_type_ids is not None:
                res["mm_token_type_ids"] = mm_token_type_ids

            return res

        except Exception as e:
            logger.error(f"KIActionDataset._process_sample error: {e}")
            return None


# ---------------------------------------------------------------------------
# Type C — Web Dataset
# ---------------------------------------------------------------------------

class KIWebDataset(_BaseKIDataset):
    """
    Type C: Dataset_Web — WebDataset-format TAR shards (image + JSON pair per sample).

    CE loss: answer_tokens only. FM loss: none (has_action=False).
    Ported from QWEN_Pretraining_Final/src/dataset.py::ProcessedWebDataset.
    Mirrors joint_dataset.WebDataset so both trainers see identical web samples.
    """

    def _discover_files(self) -> List[str]:
        if not os.path.exists(self.root_dir):
            return []
        all_shards = find_tar_shards(self.root_dir)

        result = []
        for f in all_shards:
            h = zlib.adler32(os.path.basename(f).encode()) % 100
            if self.split == "train" and h >= int(self.val_ratio * 100):
                result.append(f)
            elif self.split == "val" and h < int(self.val_ratio * 100):
                result.append(f)
        return result

    def _iter_parquet(self, fp: str, buffer: list):
        try:
            for sample in iter_tar_grouped_samples(fp):
                try:
                    processed = self._process_web_sample(sample)
                except Exception as e:
                    logger.debug(f"KIWebDataset sample error in {fp}: {e}")
                    continue

                if processed is None:
                    continue

                if self.shuffle:
                    buffer.append(processed)
                    if len(buffer) >= self.buffer_size:
                        random.shuffle(buffer)
                        yield buffer.pop()
                else:
                    yield processed
        except Exception as e:
            logger.error(f"KIWebDataset tar error {fp}: {e}")

    def _process_web_sample(self, sample: dict) -> Optional[dict]:
        image_bytes, json_data, caption = extract_sample_payload(sample)
        if image_bytes is None:
            return None

        image = load_image_from_bytes(image_bytes)
        if image is None:
            return None

        if self._is_degenerate_image(image):
            print(
                f"[DEGENERATE IMAGE] dataset={self.dataset_name} size={image.size} "
                f"(web sample skipped)",
                flush=True,
            )
            return None

        conversation = build_web_conversation(json_data, caption)
        if not conversation:
            return None

        if conversation[0]["role"] == "user":
            for part in conversation[0]["content"]:
                if isinstance(part, dict) and part.get("type") == "image":
                    part["image"] = image
                    break

        try:
            text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
        except Exception as e:
            logger.debug(f"KIWebDataset chat-template failed: {e}")
            return None

        if "<|image_pad|>" not in text and "<|vision_start|>" not in text:
            text = "<|vision_start|><|image_pad|><|vision_end|>" + text

        inputs = self._tokenize_prompt(text, [image])
        if inputs is None:
            return None

        ids = inputs["input_ids"][0]
        att = inputs["attention_mask"][0]
        mm_token_type_ids = inputs.get("mm_token_type_ids")
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[0]

        if ids.shape[0] > self.max_seq_length:
            ids = ids[: self.max_seq_length]
            att = att[: self.max_seq_length]
            if mm_token_type_ids is not None:
                mm_token_type_ids = mm_token_type_ids[: self.max_seq_length]

        labels = ids.clone()
        idx = self._find_assistant_start(ids.tolist())
        if idx > 0:
            labels[:idx] = -100
        else:
            labels[: len(labels) // 2] = -100
        labels[att == 0] = -100

        res = {
            "input_ids": ids,
            "attention_mask": att,
            "labels": labels,
            "action_trajectory": None,
            "has_action": False,
            "embodiment_id": self.embodiment_id,  # 0 for web; ignored when has_action=False
            "current_state": None,
        }

        if "pixel_values" in inputs:
            res["pixel_values"] = inputs["pixel_values"]
        if "image_grid_thw" in inputs:
            res["image_grid_thw"] = inputs["image_grid_thw"]
        if mm_token_type_ids is not None:
            res["mm_token_type_ids"] = mm_token_type_ids

        return res

    def _process_sample(self, frame_data, images, metadata, action_chunk=None, state_data=None):
        return None


# ---------------------------------------------------------------------------
# Mixed Dataset
# ---------------------------------------------------------------------------

class MixedKIDataset(IterableDataset):
    """Weighted random mixing of Type A, B, and C KI datasets."""

    def __init__(self, datasets: List[_BaseKIDataset], weights: List[float]):
        assert len(datasets) == len(weights)
        assert all(w >= 0 for w in weights) and sum(weights) > 0
        self.datasets = datasets
        total = sum(weights)
        self.weights = [w / total for w in weights]

    def __iter__(self):
        iterators = [iter(ds) for ds in self.datasets]
        while True:
            ds_idx = random.choices(range(len(self.datasets)), weights=self.weights, k=1)[0]
            try:
                sample = next(iterators[ds_idx])
                if sample is None:
                    continue
                yield sample
            except StopIteration:
                iterators[ds_idx] = iter(self.datasets[ds_idx])


# ---------------------------------------------------------------------------
# Collate Function
# ---------------------------------------------------------------------------

def ki_collate_fn(batch: list) -> dict:
    """
    Collate a mixed KI batch of Type A, B, C samples.
    Identical to joint_collate_fn — same field names and logic.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return {}

    action_dim = 14
    action_horizon = 30  # matches CHUNK_SIZE; overridden below from first robot sample
    for b in batch:
        if b.get("action_trajectory") is not None:
            action_dim = b["action_trajectory"].shape[-1]
            action_horizon = b["action_trajectory"].shape[0]
            break

    res = {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "has_action": torch.tensor([b["has_action"] for b in batch], dtype=torch.bool),
        "embodiment_id": torch.tensor(
            [b.get("embodiment_id", 0) for b in batch], dtype=torch.long
        ),
    }

    action_trajs = []
    for b in batch:
        if b.get("action_trajectory") is not None:
            action_trajs.append(b["action_trajectory"])
        else:
            action_trajs.append(torch.zeros(action_horizon, action_dim))

    all_web = not any(b["has_action"] for b in batch)
    if all_web:
        res["action_trajectory"] = None
        res["current_state"] = None
    else:
        res["action_trajectory"] = torch.stack(action_trajs)
        # Stack current_state ([B, 14]); fill zeros for web rows so the tensor
        # exists. Trainer uses this only for has_action rows, so the zeros are
        # ignored downstream.
        states = []
        for b in batch:
            cs = b.get("current_state")
            if cs is None:
                states.append(torch.zeros(action_dim))
            else:
                states.append(cs)
        res["current_state"] = torch.stack(states)

    pvs = [b["pixel_values"] for b in batch if b.get("pixel_values") is not None]
    if pvs:
        res["pixel_values"] = torch.cat(pvs, dim=0)

    grids = [b["image_grid_thw"] for b in batch if b.get("image_grid_thw") is not None]
    if grids:
        res["image_grid_thw"] = torch.cat(grids, dim=0)

    if all("mm_token_type_ids" in b for b in batch):
        res["mm_token_type_ids"] = torch.stack([b["mm_token_type_ids"] for b in batch])

    return res


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def _resolve_child_weights(
    root: str,
    override: Optional[dict],
    default_map: Optional[dict],
    label: str,
) -> List[Tuple[str, float]]:
    """Return [(subdir_path, relative_weight), ...] for children under `root`.

    - override=None: fall back to `default_map` (per-name weights) if provided,
      otherwise equal split across all on-disk children.
    - override={} or override set: strict — every on-disk child must be a key,
      every key must match an on-disk child. Weight 0 means skip.
    """
    if not (root and os.path.exists(root)):
        return []
    subdirs = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    if not subdirs:
        return []

    if override is not None:
        on_disk = set(subdirs)
        keys = set(override.keys())
        missing = on_disk - keys
        extra = keys - on_disk
        if missing:
            raise RuntimeError(
                f"{label} child weights missing for on-disk children: "
                f"{sorted(missing)} (root={root}). Set to 0 to skip."
            )
        if extra:
            raise RuntimeError(
                f"{label} child weights reference non-existent children: "
                f"{sorted(extra)} (root={root})."
            )
        return [(os.path.join(root, name), float(override[name])) for name in subdirs]

    if default_map:
        known = [n for n in subdirs if n in default_map]
        unknown = [n for n in subdirs if n not in default_map]
        rel_total = sum(default_map[n] for n in known)
        rel_unknown = (1.0 - rel_total) / len(unknown) if unknown and rel_total < 1.0 else 0.0
        return [
            (os.path.join(root, n), float(default_map.get(n, rel_unknown)))
            for n in subdirs
        ]

    per = 1.0 / len(subdirs)
    return [(os.path.join(root, n), per) for n in subdirs]


def build_full_training_datasets(
    subtask_root: str,
    action_root: str,
    web_root: str,
    processor,
    fast_tokenizer=None,
    subtask_weight: float = 0.45,
    action_weight: float = 0.15,
    web_weight: float = 0.40,
    split: str = "train",
    rank: int = 0,
    world_size: int = 1,
    max_seq_length: int = 2048,
    chunk_size: int = 30,
    buffer_size: int = 100,
    val_ratio: float = 0.05,
    media_type: str = "image",
    use_image_augmentation: bool = False,
    # [SHORT-RUN] see _BaseKIDataset.__init__ for explanation. Full training: leave default.
    norm_stats_subdir: str = "norm_stats_delta",
    subtask_child_weights: Optional[dict] = None,
    action_child_weights: Optional[dict] = None,
    web_child_weights: Optional[dict] = None,
    embodiment_id_map: Optional[dict] = None,
    start_episode: Optional[int] = None,
    end_episode: Optional[int] = None,
) -> MixedKIDataset:
    """Build and return a MixedKIDataset from three dataset roots.

    Per-scope child weight overrides (`*_child_weights`) take precedence over the
    built-in defaults. When provided, every on-disk child must be listed — use
    weight 0 to exclude a child from the mixer.

    embodiment_id_map: optional {dataset_basename: int_id} mapping. The id is
    written into every sample emitted by that dataset and is used at training
    time to look up the right per-embodiment Cholesky in the noise sampler.
    Web datasets always emit id=0 (ignored when has_action=False). If None, all
    parquet datasets get id=0 (legacy / pooled-Σ behaviour).
    """
    embodiment_id_map = embodiment_id_map or {}
    common_kwargs = dict(
        processor=processor,
        fast_tokenizer=fast_tokenizer,
        shuffle=(split == "train"),
        buffer_size=buffer_size,
        max_seq_length=max_seq_length,
        chunk_size=chunk_size,
        rank=rank,
        world_size=world_size,
        split=split,
        val_ratio=val_ratio,
        media_type=media_type,
        use_image_augmentation=use_image_augmentation,
        norm_stats_subdir=norm_stats_subdir,
        start_episode=start_episode,
        end_episode=end_episode,
    )

    datasets = []
    weights = []

    def _add_parquet_scope(root, top_weight, override, cls, label):
        if not (root and os.path.exists(root) and top_weight > 0):
            return
        resolved = _resolve_child_weights(root, override, None, label)
        if not resolved:
            try:
                eid = int(embodiment_id_map.get(os.path.basename(root), 0))
                ds = cls(root_dir=root, embodiment_id=eid, **common_kwargs)
                if ds.items:
                    datasets.append(ds)
                    weights.append(top_weight)
            except Exception as e:
                logger.warning(f"Skipping {label} dataset {root}: {e}")
            return
        rel_total = sum(r for _, r in resolved if r > 0)
        if rel_total <= 0:
            logger.info(f"All {label} children zero-weighted; skipping scope.")
            return
        for sd, rel in resolved:
            if rel <= 0:
                logger.info(f"Skipping {label} child {os.path.basename(sd)}: zero weight")
                continue
            try:
                eid = int(embodiment_id_map.get(os.path.basename(sd), 0))
                ds = cls(root_dir=sd, embodiment_id=eid, **common_kwargs)
                if ds.items:
                    datasets.append(ds)
                    weights.append(top_weight * rel / rel_total)
            except Exception as e:
                logger.warning(f"Skipping {label} dataset {sd}: {e}")

    def _add_web_scope(root, top_weight, override):
        if not (root and os.path.exists(root) and top_weight > 0):
            return
        is_val = (split == "val")
        resolved = _resolve_child_weights(root, override, WEB_CHILD_WEIGHTS, "web")
        if not resolved:
            ds = KIWebDataset(root_dir=root, **common_kwargs)
            if not ds.items:
                if is_val:
                    logger.warning(
                        f"Web dataset under {root} has no val shards "
                        f"(val_ratio={val_ratio}) — skipping from validation."
                    )
                    return
                raise RuntimeError(
                    f"Web dataset under {root} produced zero shards — check path and tar layout."
                )
            datasets.append(ds)
            weights.append(top_weight)
            return
        rel_total = sum(r for _, r in resolved if r > 0)
        if rel_total <= 0:
            logger.info("All web children zero-weighted; skipping scope.")
            return
        for sd, rel in resolved:
            name = os.path.basename(sd)
            if rel <= 0:
                logger.info(f"Skipping web dataset {name}: zero relative weight")
                continue
            ds = KIWebDataset(root_dir=sd, **common_kwargs)
            if not ds.items:
                if is_val:
                    logger.warning(
                        f"Web dataset {name} has no val shards "
                        f"(val_ratio={val_ratio}) — skipping from validation."
                    )
                    continue
                raise RuntimeError(
                    f"Web dataset {name} under {sd} produced zero shards — "
                    f"check path and tar layout."
                )
            datasets.append(ds)
            weights.append(top_weight * rel / rel_total)

    _add_parquet_scope(subtask_root, subtask_weight, subtask_child_weights,
                       KISubtaskDataset, "subtask")
    _add_parquet_scope(action_root, action_weight, action_child_weights,
                       KIActionDataset, "action")
    _add_web_scope(web_root, web_weight, web_child_weights)

    if not datasets:
        raise RuntimeError("No KI datasets found. Check dataset root paths.")

    logger.info(f"Built MixedKIDataset with {len(datasets)} sub-datasets, "
                f"weights={[round(w, 3) for w in weights]}")
    return MixedKIDataset(datasets, weights)
