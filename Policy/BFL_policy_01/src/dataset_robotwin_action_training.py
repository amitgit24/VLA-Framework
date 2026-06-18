import os
import json
import logging
import random
import zlib
import ast
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

from dataset_action_training import collate_processed_batch as custom_collate_fn, create_dummy_batch

try:
    import decord
    from decord import VideoReader
    decord.bridge.set_bridge("native")
except ImportError:
    pass

logger = logging.getLogger(__name__)

def find_files_fast(directory, extensions):
    matches = []
    if not os.path.exists(directory):
        return matches
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(extensions):
                matches.append(os.path.join(root, f))
    return matches

def get_assistant_mask_index(ids, assistant_pattern):
    content = ids.tolist()
    n = len(assistant_pattern)
    for i in range(len(content) - n + 1):
        if content[i : i + n] == assistant_pattern:
            return i + n
    return -1

class RobotwinActionDataset(IterableDataset):
    """
    Focused Dataset Loader exclusively for Robotwin Action Expert Training.
    Forces:
    - prompt format: [Image] Instruction [Robot subtask] state : [normalized state]
    - target format: subtask annotation
    - continuous_actions: loaded, behaviour-transformed (delta arm, absolute gripper, z-scored)
    - infinite looping for max_steps based training
    """
    def __init__(
        self,
        root_dir,
        processor,
        max_seq_length=2048,
        chunk_size=30,
        rank=0,
        world_size=1,
        split="train",
        val_ratio=0.15,
        buffer_size=50,
        start_episode=None,
        end_episode=None,
        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # Independently blank the natural-language instruction, the assistant
        # subtask annotation, and the binned-state substring in the prompt
        # with the given probabilities. Each is an independent Bernoulli roll
        # per sample. Only applied when split == "train". To revert, set all
        # three to 0.0 (or delete the kwargs and the dropout blocks in
        # _process_sample below).
        instruction_dropout_rate=0.0,
        subtask_dropout_rate=0.0,
        state_dropout_rate=0.0,
    ):
        self.root_dir = root_dir
        self.processor = processor
        self.max_seq_length = max_seq_length
        self.chunk_size = chunk_size
        self.rank = rank
        self.world_size = world_size
        self.split = split
        self.val_ratio = val_ratio
        self.buffer_size = buffer_size

        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # Stored only; consumed in _process_sample. Disabled when split != "train".
        self.instruction_dropout_rate = float(instruction_dropout_rate)
        self.subtask_dropout_rate = float(subtask_dropout_rate)
        self.state_dropout_rate = float(state_dropout_rate)

        self.data_dir = os.path.join(root_dir, "data")
        self.videos_dir = os.path.join(root_dir, "videos")

        # 0. LeRobot task map: meta/tasks.jsonl gives {task_index: instruction}.
        # In the LeRobot format the language instruction is stored here (not as a
        # flat "instruction" parquet column), so we resolve it via task_index.
        self.task_map = self._load_task_map()

        # 1. Load Normalization Stats for Proprioceptive State
        self.dataset_stats = {}
        stats_path = os.path.join(self.root_dir, "dataset_stats.json")
        if os.path.exists(stats_path):
            with open(stats_path, "r") as f:
                stats = json.load(f)
                if "state" in stats:
                    self.dataset_stats = stats
                else:
                    self.dataset_stats = stats.get(os.path.basename(root_dir), stats)

        # 2. Load Behavior-aligned Action Normalization (mu/sigma)
        # Per-(timestep,dim) delta normalization stats — same directory/file names
        # as the KI full-training dataset (norm_stats_delta/delta_mu.npy) so that
        # action-training checkpoints hand off to train_full_training.py without
        # any stat renaming.
        self.action_mu = None
        self.action_sigma = None
        norm_stats_dir = os.path.join(self.root_dir, "norm_stats_delta")
        mu_path = os.path.join(norm_stats_dir, "delta_mu.npy")
        sigma_path = os.path.join(norm_stats_dir, "delta_sigma.npy")
        if os.path.exists(mu_path) and os.path.exists(sigma_path):
            self.action_mu = np.load(mu_path).astype(np.float32)
            self.action_sigma = np.maximum(np.load(sigma_path).astype(np.float32), 1e-6)

        # 3. Delta mask for RoboTwin (14 dims): 6 arm(True), 1 gripper(False), 6 arm(True), 1 gripper(False)
        self.delta_mask = np.array([True]*6 + [False] + [True]*6 + [False], dtype=bool)

        # 4. Discover Files (with train/val deterministic splitting)
        all_files = sorted(find_files_fast(self.data_dir, (".parquet",)))
        self.items = []
        for f in all_files:
            try:
                ep_idx = int(os.path.basename(f).split("_")[1].split(".")[0])
                if start_episode is not None and ep_idx < start_episode: continue
                if end_episode is not None and ep_idx > end_episode: continue
            except:
                pass

            h = zlib.adler32(os.path.basename(f).encode("utf-8")) % 100
            if self.split == "train" and h >= (self.val_ratio * 100):
                self.items.append(f)
            elif self.split == "val" and h < (self.val_ratio * 100):
                self.items.append(f)

        self.available_cameras = self._discover_cameras()
        if self.rank == 0:
            logger.info(f"Initialized Robotwin Action Dataset ({self.split}): {len(self.items)} files found.")

    def _load_task_map(self):
        """Read meta/tasks.jsonl → {task_index: instruction}. Empty if absent."""
        task_map = {}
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

    def _resolve_instruction(self, frame_data):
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

    def _discover_cameras(self):
        """Camera keys (observation.images.*) — works for both the flat layout
        (videos/<cam>/<chunk>/ep.mp4) and the LeRobot layout
        (videos/<chunk>/<cam>/ep.mp4) by scanning every mp4 path component."""
        cameras = set()
        if not os.path.exists(self.videos_dir):
            return []
        for mp4 in find_files_fast(self.videos_dir, (".mp4",)):
            rel = os.path.relpath(mp4, self.videos_dir)
            for part in rel.split(os.sep):
                if "observation.images" in part:
                    cameras.add(part)
        if not cameras:  # fallback: legacy top-level cam dirs
            for item in os.listdir(self.videos_dir):
                if "observation.images" in item:
                    cameras.add(item)
        return sorted(cameras)

    def _normalize_state(self, data):
        if "state" not in self.dataset_stats:
            return data
        try:
            p01 = np.array(self.dataset_stats["state"]["p01"], dtype=np.float32)
            p99 = np.array(self.dataset_stats["state"]["p99"], dtype=np.float32)
            denom = p99 - p01
            denom[denom == 0] = 1.0
            norm = 2.0 * (data - p01) / denom - 1.0
            return np.clip(norm, -1.0, 1.0)
        except Exception:
            return data

    def _safe_parse(self, val):
        if val is None: return None
        if isinstance(val, (list, np.ndarray)):
            if len(val) == 0: return np.array([], dtype=np.float32)
            return np.array(val, dtype=np.float32)
        if isinstance(val, str):
            try:
                parsed = ast.literal_eval(val)
                return np.array(parsed, dtype=np.float32)
            except:
                try:
                    content = val.replace("[", "").replace("]", "").replace("\n", " ")
                    nums = [float(x) for x in content.split(",") if x.strip()] if "," in content else [float(x) for x in content.split() if x.strip()]
                    return np.array(nums, dtype=np.float32)
                except:
                    return None
        return None

    def _process_sample(self, frame_data, images, action_chunk=None, state_data=None, is_video=False):
        # 1. Base Instruction (flat column, else LeRobot task_index → tasks.jsonl)
        instruction = self._resolve_instruction(frame_data) or "Do the task."

        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # Drop the natural-language instruction with probability
        # `instruction_dropout_rate` (train split only). The "[Robot subtask]"
        # tag and state injection further down are kept intact so the model
        # always sees a syntactically valid prompt; only the task-name shortcut
        # is removed. Rationale: shuffle diagnostic showed text-shuffle ratio
        # of ~92× on training data, i.e., the instruction string was the
        # dominant conditioning signal and the model was ignoring vision.
        # To revert: set `instruction_dropout_rate=0.0` (or delete this block).
        if self.split == "train" and self.instruction_dropout_rate > 0:
            if random.random() < self.instruction_dropout_rate:
                instruction = ""

        # 2. Append [Robot subtask] exactly as VLM expects
        instruction = f"{instruction} [Robot subtask]" if instruction else "[Robot subtask]"

        # 3. Inject State (Normalized & Binned to 0-255)
        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # Independently drop the binned-state substring with probability
        # `state_dropout_rate` (train split only). Independent roll from the
        # instruction- and subtask-dropouts above. Rationale: binned joint
        # positions are highly predictive of the next-action delta chunk and
        # likely the dominant text-side conditioning signal — instruction
        # dropout alone left this channel intact, so the model could keep
        # using state to bypass vision. To revert: set `state_dropout_rate=0.0`.
        drop_state = (
            self.split == "train"
            and self.state_dropout_rate > 0
            and random.random() < self.state_dropout_rate
        )
        raw_state = state_data if state_data is not None else self._safe_parse(
            frame_data.get("observation.state", frame_data.get("state", None))
        )
        if raw_state is not None and len(raw_state) > 0 and not drop_state:
            s_arr = self._normalize_state(np.array(raw_state, dtype=np.float32))
            s_bins = np.round((s_arr + 1.0) / 2.0 * 255).astype(int)
            state_str = " ".join(map(str, s_bins.tolist()))
            instruction = f"{instruction} state : {state_str}"

        # 4. Extract Subtask Annotation (Assistant Target)
        subtask_text = frame_data.get("subtask_annotation", "Perform action")
        if isinstance(subtask_text, (list, np.ndarray)) and len(subtask_text) > 0:
            subtask_text = str(subtask_text[0])
        elif not isinstance(subtask_text, str):
            subtask_text = str(subtask_text)

        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        # Independently drop the assistant subtask annotation with probability
        # `subtask_dropout_rate` (train split only). The subtask string is in
        # the captured KV cache the action expert reads from, so blanking it
        # here removes another text-side shortcut. Independent roll from the
        # instruction-dropout above (a sample can have both, neither, or one).
        # To revert: set `subtask_dropout_rate=0.0` (or delete this block).
        if self.split == "train" and self.subtask_dropout_rate > 0:
            if random.random() < self.subtask_dropout_rate:
                subtask_text = ""

        # 5. Process Continuous Actions (BUG 3 FIX: chunk pre-built by __iter__)
        # action_chunk is a list of 30 per-frame action arrays (each [14])
        # state_data is the state at start_t used for delta transform
        continuous_actions = None
        if action_chunk is not None and len(action_chunk) > 0:
            continuous_actions = np.asarray(action_chunk, dtype=np.float32)
            if continuous_actions.ndim == 1:
                continuous_actions = continuous_actions[None, :]

            # (a) Delta transform: arm joints relative to state, grippers absolute
            if state_data is not None:
                state_arr = np.asarray(state_data, dtype=np.float32)
                if state_arr.shape[-1] == continuous_actions.shape[-1]:
                    continuous_actions[:, self.delta_mask] -= state_arr[self.delta_mask]

            # (b) Per-timestep z-score normalization
            if self.action_mu is not None and self.action_sigma is not None:
                T_c = continuous_actions.shape[0]
                if self.action_mu.shape[0] >= T_c and self.action_mu.shape[1] == continuous_actions.shape[1]:
                    continuous_actions = (continuous_actions - self.action_mu[:T_c]) / self.action_sigma[:T_c]

        # 6. Construct Vision + Text Prompt
        user_content = []
        videos_to_process = []
        if is_video:
            videos_to_process = images if not (images and isinstance(images[0], Image.Image)) else [images]
            for i in range(len(videos_to_process)):
                user_content.append({"type": "video", "video": videos_to_process[i]})
        else:
            for img in images:
                user_content.append({"type": "image", "image": img})

        user_content.append({"type": "text", "text": instruction})

        conversation = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": [{"type": "text", "text": subtask_text}]},
        ]
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)

        # Vision manual pads for Qwen3-VL
        if not is_video and "<|image_pad|>" not in text and "<|vision_start|>" not in text:
            text = "".join(["<|vision_start|><|image_pad|><|vision_end|>"] * len(images)) + text
        if is_video and "<|video_pad|>" not in text and "<|vision_start|>" not in text:
            text = "".join(["<|vision_start|><|video_pad|><|vision_end|>"] * len(videos_to_process)) + text

        # 7. Tokenization
        if is_video:
            inputs = self.processor(
                text=[text], videos=[videos_to_process],
                padding="max_length", truncation=True, max_length=self.max_seq_length, return_tensors="pt"
            )
        else:
            inputs = self.processor(
                text=[text], images=images,
                padding="max_length", truncation=True, max_length=self.max_seq_length, return_tensors="pt"
            )

        res = {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "labels": inputs["input_ids"][0].clone(),
        }

        # 8. Mask user prompt (Loss only on assistant subtask text)
        try:
            assistant_pattern = self.processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        except:
            assistant_pattern = [151644, 77091, 198]

        mask_idx = get_assistant_mask_index(res["input_ids"], assistant_pattern)
        if mask_idx != -1:
            res["labels"][:mask_idx] = -100

        pad_mask = res["input_ids"] == self.processor.tokenizer.pad_token_id
        if res["labels"].shape == pad_mask.shape:
            res["labels"][pad_mask] = -100

        if continuous_actions is not None:
            res["continuous_actions"] = torch.from_numpy(continuous_actions).float()

        if "pixel_values" in inputs: res["pixel_values"] = inputs["pixel_values"]
        if "pixel_values_videos" in inputs: res["pixel_values_videos"] = inputs["pixel_values_videos"]
        if "image_grid_thw" in inputs: res["image_grid_thw"] = inputs["image_grid_thw"]
        if "video_grid_thw" in inputs: res["video_grid_thw"] = inputs["video_grid_thw"]
        # Required by Qwen3-VL for multimodal RoPE (M-RoPE) when pixel_values are present.
        # Omitting it causes: "mm_token_type_ids is missing" RuntimeError on model forward.
        if "mm_token_type_ids" in inputs: res["mm_token_type_ids"] = inputs["mm_token_type_ids"][0]

        return res

    def __iter__(self):
        worker_info = get_worker_info()
        num_workers = worker_info.num_workers if worker_info else 1
        worker_id = worker_info.id if worker_info else 0

        # Subsample files for DDP and Workers
        total_shards = self.world_size * num_workers
        global_worker_id = self.rank * num_workers + worker_id

        worker_files = [f for i, f in enumerate(self.items) if i % total_shards == global_worker_id]
        if not worker_files:
            return iter([])

        buffer = []
        while True:  # Infinite Loop to support MAX_STEPS seamlessly
            if self.split == "train":
                random.shuffle(worker_files)

            for file_path in worker_files:
                try:
                    df = pd.read_parquet(file_path)
                    frames = df.to_dict(orient="records")
                    T = len(frames)
                    if T < self.chunk_size + 1:
                        continue

                    # BUG 4b FIX: derive chunk subdir and episode filename from parquet path
                    # Parquet: data/chunk_00/episode_04244.parquet
                    # Video:   videos/cam/chunk_00/episode_04244.mp4
                    rel_path = os.path.relpath(file_path, self.data_dir)
                    chunk = rel_path.split(os.sep)[0] if os.sep in rel_path else None
                    episode_filename = os.path.basename(file_path).replace(".parquet", ".mp4")

                    # Open VideoReaders once per episode (not per frame)
                    vrs = {}
                    for cam in self.available_cameras:
                        # Try both layouts: LeRobot videos/<chunk>/<cam>/ep.mp4 and
                        # legacy videos/<cam>/<chunk>/ep.mp4 (+ flat fallbacks).
                        candidates = []
                        if chunk is not None:
                            candidates.append(os.path.join(self.videos_dir, chunk, cam, episode_filename))
                            candidates.append(os.path.join(self.videos_dir, cam, chunk, episode_filename))
                        candidates.append(os.path.join(self.videos_dir, cam, episode_filename))
                        for vp in candidates:
                            if os.path.exists(vp):
                                try:
                                    vrs[cam] = VideoReader(vp)
                                except Exception:
                                    pass
                                break

                    # Random start_t: one sample per episode visit (mirrors dataset.py)
                    # Infinite loop revisits each episode with a new start_t
                    start_t = random.randint(0, T - self.chunk_size - 1)

                    # BUG 3 FIX: build action chunk from future frames
                    # chunk = actions[start_t+1 : start_t+1+chunk_size], state = states[start_t]
                    future_slice = frames[start_t + 1 : start_t + 1 + self.chunk_size]
                    raw_chunk = [self._safe_parse(f.get("action", [])) for f in future_slice]
                    if len(raw_chunk) != self.chunk_size or any(x is None for x in raw_chunk):
                        del vrs
                        continue

                    state_data = self._safe_parse(frames[start_t].get("observation.state", None))
                    f_idx = frames[start_t].get("frame_index", start_t)

                    # Load images at start_t from cached VideoReaders
                    images = []
                    for cam in self.available_cameras:
                        if cam in vrs:
                            try:
                                f_safe = min(f_idx, len(vrs[cam]) - 1)
                                image = Image.fromarray(vrs[cam][f_safe].asnumpy())
                                w, h = image.size
                                if max(w, h) > 336:
                                    image.thumbnail((336, 336), Image.Resampling.LANCZOS)
                                images.append(image)
                            except Exception:
                                pass
                    if not images:
                        print(f"No images found for {vp}")
                        images.append(Image.new("RGB", (224, 224), color="black"))

                    res = self._process_sample(
                        frames[start_t], images,
                        action_chunk=raw_chunk, state_data=state_data
                    )
                    del vrs

                    if res:
                        buffer.append(res)

                    if len(buffer) >= self.buffer_size:
                        if self.split == "train":
                            random.shuffle(buffer)
                        for b in buffer:
                            yield b
                        buffer = []

                except Exception as e:
                    logger.warning(f"Error processing {file_path}: {e}")

            if buffer:
                if self.split == "train":
                    random.shuffle(buffer)
                for b in buffer:
                    yield b
                buffer = []

            if self.split == "val":
                break  # Don't infinite loop for validation

def create_processed_dataloader(
    base_path,
    processor,
    action_processor=None,  # Included for compatibility, unused
    batch_size=16,
    num_workers=4,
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
    # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
    instruction_dropout_rate=0.0,
    subtask_dropout_rate=0.0,
    state_dropout_rate=0.0,
):
    dataset = RobotwinActionDataset(
        root_dir=base_path,
        processor=processor,
        max_seq_length=max_seq_length,
        chunk_size=chunk_size,
        rank=rank,
        world_size=world_size,
        split=split,
        val_ratio=val_ratio,
        buffer_size=buffer_size,
        start_episode=start_episode,
        end_episode=end_episode,
        # [REVERTIBLE: A6 instruction-dropout — 2026-05-01]
        instruction_dropout_rate=instruction_dropout_rate,
        subtask_dropout_rate=subtask_dropout_rate,
        state_dropout_rate=state_dropout_rate,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        collate_fn=custom_collate_fn,
    )
    return loader
