import os
import zlib
import sys
import glob
import json
import random
import torch
import numpy as np
import pandas as pd
from PIL import Image
import torch.nn as nn


class Qwen3VLVisionPatchEmbedLinear(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        # Calculate flattened patch dimension
        self.flattened_patch_dim = (
            self.in_channels * self.temporal_patch_size * (self.patch_size**2)
        )

        # Replace Conv3d with Linear GEMM
        self.proj = nn.Linear(self.flattened_patch_dim, self.embed_dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        # View input as 2D matrix for GEMM
        hidden_states = hidden_states.view(-1, self.flattened_patch_dim)
        # Apply the linear projection
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype))
        return hidden_states


def replace_conv_with_linear(model):
    """Dynamically swaps the Conv3d patch embedder with the Linear GEMM version."""
    # Handle Qwen3VLForConditionalGeneration structure which wraps the model in self.model
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        vision_model = model.model.visual
    elif hasattr(model, "visual"):
        vision_model = model.visual
    else:
        raise ValueError(f"Could not find 'visual' module in {type(model)}")

    old_embed = vision_model.patch_embed
    old_conv = old_embed.proj

    new_embed = Qwen3VLVisionPatchEmbedLinear(vision_model.config)

    with torch.no_grad():
        # Flatten [1024, 3, 2, 16, 16] to [1024, 1536]
        flattened_weights = old_conv.weight.view(old_conv.weight.size(0), -1)
        new_embed.proj.weight.copy_(flattened_weights)
        if old_conv.bias is not None:
            new_embed.proj.bias.copy_(old_conv.bias)

    # Replace the module inside the vision encoder
    vision_model.patch_embed = new_embed
    # Move to correct device and dtype
    vision_model.patch_embed.to(
        device=old_conv.weight.device, dtype=old_conv.weight.dtype
    )
    print(
        "\n>>> DYNAMIC PATCH: Successfully replaced Conv3d patch embedding with Linear GEMM!"
    )


from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    PreTrainedTokenizerFast,
)

# Add parent dir to path for src import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from src.tokenizer.action_processor import UniversalActionProcessor
    from decord import VideoReader, cpu

    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False
    print("Warning: decord not found. Video loading might fail.")


import copy


class InferencePipeline:
    def __init__(
        self,
        checkpoint_path,
        base_path="/mnt/3466ADC766AD8A66/1. QWEN_pretraining/Pretraining_dataset",
    ):
        self.base_path = base_path
        self.device = "cuda:0"

        # Clear debug images folder on init
        out_dir = "debug_inference_images"
        if os.path.exists(out_dir):
            import shutil

            try:
                shutil.rmtree(out_dir)
                print(f"Cleared debug folder: {out_dir}")
            except Exception as e:
                print(f"Failed to clear debug folder: {e}")
        os.makedirs(out_dir, exist_ok=True)

        # Load Default Model (Conv3d)
        print(f"Loading Model A (Default Conv3d) from {checkpoint_path}...")
        self.model_conv3d = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model_conv3d.eval()

        # Load Linear Model (Deep Copy from memory and patch to save time/VRAM if possible, or load fresh)
        print(f"Loading Model B (Linear GEMM) from {checkpoint_path}...")
        # Since it's huggingface, we load a fresh instance to avoid shared parameter references
        self.model_linear = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model_linear.eval()

        # Apply the linear patch to the second model
        replace_conv_with_linear(self.model_linear)

        # Load Processor
        try:
            self.processor = AutoProcessor.from_pretrained(
                checkpoint_path, trust_remote_code=True
            )
        except:
            base_model = "/mnt/3466ADC766AD8A66/1. QWEN_pretraining/QWEN_model_02/Qwen3-VL-2B-Instruct"
            self.processor = AutoProcessor.from_pretrained(
                base_model, trust_remote_code=True
            )

        # Load Action Processor
        self.action_processor = None
        tok_path = os.path.join(os.path.dirname(__file__), "../src/tokenizer")
        if os.path.exists(tok_path):
            try:
                self.action_processor = UniversalActionProcessor.from_pretrained(
                    tok_path
                )
                print("Action Processor loaded.")
            except Exception as e:
                print(f"Failed to load Action Processor: {e}")

        # Load Stats
        self.stats = {}
        stats_path = os.path.join(base_path, "dataset_stats.json")
        if os.path.exists(stats_path):
            with open(stats_path, "r") as f:
                self.stats = json.load(f)

        # Action Mapping Anchor (Matches data_loader_v2.py)
        # Note: self.processor.tokenizer is the correct way to get vocab size
        self.mapping_anchor = len(self.processor.tokenizer) - 1 - 200

    def _normalize_data(self, data, stats, key):
        """Normalizes data to [-1, 1] using p01 and p99 stats (Industry Standard)"""
        if not stats or key not in stats:
            return data

        try:
            p01 = np.array(stats[key]["p01"], dtype=np.float32)
            p99 = np.array(stats[key]["p99"], dtype=np.float32)

            # Ensure dims match
            if data.shape[-1] != p01.shape[0]:
                return data

            # Avoid division by zero
            denom = p99 - p01
            denom[denom == 0] = 1.0

            # Normalize: 2 * (x - min) / (max - min) - 1
            norm = 2.0 * (data - p01) / denom - 1.0

            # Clip to [-1, 1]
            return np.clip(norm, -1.0, 1.0)
        except:
            return data

    def load_metadata(self, ds_path):
        """Load episode metadata if available"""
        meta = {}
        meta_path = os.path.join(ds_path, "meta", "episodes.jsonl")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    for line in f:
                        d = json.loads(line)
                        if "episode_index" in d:
                            meta[d["episode_index"]] = d
                print(f"Loaded metadata for {len(meta)} episodes.")
            except Exception as e:
                print(f"Error loading metadata: {e}")
        return meta

    def load_random_sample(
        self, dataset_name, dataset_type="action", split="val", val_ratio=0.15
    ):
        # Resolve path
        ds_path = None
        candidates = [
            os.path.join(
                self.base_path, f"Dataset_{dataset_type.capitalize()}", dataset_name
            ),
            os.path.join(self.base_path, f"Dataset_{dataset_type}", dataset_name),
            os.path.join(self.base_path, dataset_name),
        ]

        print(f"Searching for dataset in:")
        for p in candidates:
            exists = os.path.exists(p)
            print(f"  - {p} [{'FOUND' if exists else 'MISSING'}]")
            if exists:
                ds_path = p
                break

        if not ds_path:
            print(f"Dataset {dataset_name} not found.")
            # Helpful listing
            parent = os.path.join(
                self.base_path, f"Dataset_{dataset_type.capitalize()}"
            )
            if not os.path.exists(parent):
                parent = os.path.join(self.base_path, f"Dataset_{dataset_type}")

            if os.path.exists(parent):
                print(f"Available datasets in {parent}:")
                for d in sorted(os.listdir(parent)):
                    if os.path.isdir(os.path.join(parent, d)):
                        print(f"  - {d}")
            return None

        # --- WEB DATASET HANDLING ---
        if dataset_type == "web":
            import tarfile

            # Find tar files
            tars = sorted(
                glob.glob(os.path.join(ds_path, "**", "*.tar"), recursive=True)
            )
            if not tars:
                print("No .tar files found for web dataset.")
                return None

            # Pick random tar
            tar_path = random.choice(tars)
            print(f"Selected Web Tar: {tar_path}")

            try:
                # Read tar
                with tarfile.open(tar_path, "r") as tar:
                    # Collect keys (basenames)
                    keys = set()
                    members = []
                    for m in tar.getmembers():
                        if m.isfile():
                            members.append(m)
                            base = os.path.basename(m.name).split(".")[0]
                            keys.add(base)

                    if not keys:
                        return None

                    # Pick random key
                    key = random.choice(list(keys))

                    # Find image and text for this key
                    img_member = None
                    txt_member = None

                    for m in members:
                        if key in m.name:
                            if m.name.endswith((".jpg", ".jpeg", ".png", ".webp")):
                                img_member = m
                            elif m.name.endswith((".txt", ".json", ".caption")):
                                txt_member = m

                    images = []
                    text = "Describe this image."  # Default

                    if img_member:
                        f = tar.extractfile(img_member)
                        img = Image.open(f).convert("RGB")
                        images.append(img)

                    if txt_member:
                        f = tar.extractfile(txt_member)
                        content = f.read().decode("utf-8")

                        # --- Enhanced JSON Parsing Logic (Matches data_loader_v2) ---
                        if txt_member.name.endswith(".json"):
                            try:
                                d = json.loads(content)

                                # Priority 1: Conversations (LLaVA)
                                if (
                                    "conversations" in d
                                    and isinstance(d["conversations"], list)
                                    and d["conversations"]
                                ):
                                    convs = d["conversations"]
                                    if convs[0]["from"] == "human":
                                        text = (
                                            convs[0]["value"]
                                            .replace("<image>", "")
                                            .strip()
                                        )
                                        # Find first GPT response
                                        for turn in convs[1:]:
                                            if turn["from"] == "gpt":
                                                gt_text = turn["value"]
                                                break
                                        else:
                                            gt_text = "No assistant response found."
                                    else:
                                        text = "Invalid conversation format."
                                        gt_text = str(convs)

                                # Priority 2: Instruction / Output (Cambrian)
                                elif "instruction" in d and "output" in d:
                                    text = d["instruction"]
                                    gt_text = d["output"]

                                # Priority 3: Caption keys
                                else:
                                    cap = (
                                        d.get("caption")
                                        or d.get("text")
                                        or d.get("description")
                                        or d.get("llava_caption")  # Seen in some sets
                                        or d.get("blip_caption")
                                    )
                                    if cap:
                                        text = "Describe this image."
                                        gt_text = cap
                                    else:
                                        # Fallback dump
                                        text = "Describe this image."
                                        gt_text = str(d)[:200]

                            except Exception as e:
                                text = "JSON Error"
                                gt_text = str(e)
                        else:
                            # Plain text file (Caption)
                            text = "Describe this image."
                            gt_text = content.strip()

                    return {
                        "images": images,
                        "text": text,
                        "state": "",  # No state for web
                        "ground_truth": gt_text,
                        "dataset_type": "web",
                        "action_dim": None,
                    }
            except Exception as e:
                print(f"Error reading tar: {e}")
                return None
        # ----------------------------

        # Load Metadata
        meta_dict = self.load_metadata(ds_path)

        # Find Parquet Files
        files = sorted(
            glob.glob(os.path.join(ds_path, "data", "**", "*.parquet"), recursive=True)
        )
        if not files:
            print("No parquet files found.")
            return None

        # Apply Split Filtering (Deterministic logic matching data_loader_v2.py)
        if split in ["train", "val"]:
            filtered_files = []
            for f in files:
                h = zlib.adler32(os.path.basename(f).encode("utf-8")) % 100
                if split == "train":
                    if h >= (val_ratio * 100):
                        filtered_files.append(f)
                elif split == "val":
                    if h < (val_ratio * 100):
                        filtered_files.append(f)

            if not filtered_files:
                print(f"No files found for split: {split} (Ratio: {val_ratio})")
                return None

            files = filtered_files
            print(f"Filtered to {len(files)} files for split: {split}")

        # Pick Random File
        fp = random.choice(files)
        print(f"Selected File: {fp}")

        try:
            df = pd.read_parquet(fp)
        except Exception as e:
            print(f"Error reading parquet: {e}")
            return None

        if len(df) == 0:
            return None

        # Pick Random Frame
        # Match training logic: limit start_t to ensure full chunk exists
        chunk_size = 16
        max_idx = max(0, len(df) - chunk_size)
        idx = random.randint(0, max_idx)
        row = df.iloc[idx]

        # Extract Metadata
        # Handle state (Matches data_loader_v2.py logic)
        state_str = ""
        raw_state = row.get("observation.state", None)
        if raw_state is not None:
            state = np.array(raw_state, dtype=np.float32)
            if dataset_name in self.stats:
                stats = self.stats[dataset_name]
                # 1. Normalize using p01/p99 stats to [-1, 1]
                state = self._normalize_data(state, stats, "state")

                # 2. Binning Logic: Range [-1, 1] -> [0, 255]
                state = np.clip(state, -1.0, 1.0)
                state = (state + 1.0) / 2.0
                s_bins = np.round(state * 255).astype(int)
                state_str = " ".join(map(str, s_bins.tolist()))
            else:
                # Fallback heuristic if no stats found
                if state.max() <= 1.0 and state.min() >= -1.0:
                    state = ((state + 1) / 2 * 255).astype(int)
                elif state.max() < 256 and state.min() >= 0:
                    state = state.astype(int)
                else:
                    s_min, s_max = state.min(), state.max()
                    if s_max > s_min:
                        state = ((state - s_min) / (s_max - s_min) * 255).astype(int)
                    else:
                        state = np.zeros_like(state, dtype=int)
                state_str = " ".join(map(str, state.flatten().tolist()))

        # Infer chunk and ep_idx from filename
        fname = os.path.basename(fp)
        try:
            ep_idx_str = fname.split("_")[1].split(".")[0]
            ep_idx = int(ep_idx_str)
        except:
            ep_idx = -1
            ep_idx_str = "000000"

        chunk = fp.split("/")[-2]  # parent dir

        # Extract Text/Instruction
        instruction = "Do the task."  # Default

        # Try to get instruction from parquet file first
        if "instruction" in row and row["instruction"] is not None:
            inst = row["instruction"]
            if isinstance(inst, (list, np.ndarray)):
                if len(inst) > 0:
                    instruction = str(inst[0])
            else:
                instruction = str(inst)
        elif "language_annotation" in row and row["language_annotation"] is not None:
            inst = row["language_annotation"]
            if isinstance(inst, (list, np.ndarray)):
                if len(inst) > 0:
                    instruction = str(inst[0])
            else:
                instruction = str(inst)
        elif ep_idx in meta_dict:
            tasks = meta_dict[ep_idx].get("tasks", [])
            if tasks:
                instruction = str(tasks[0])

        # Load Images
        images = []
        video_dir = os.path.join(ds_path, "videos")

        if os.path.exists(video_dir):
            # Discover cameras first
            cams = []
            for item in os.listdir(video_dir):
                item_path = os.path.join(video_dir, item)
                if os.path.isdir(item_path):
                    has_mp4s = any(s.endswith(".mp4") for s in os.listdir(item_path))
                    if has_mp4s:
                        cams.append(item)
                    else:
                        for sub in os.listdir(item_path):
                            sub_path = os.path.join(item_path, sub)
                            if os.path.isdir(sub_path) and any(
                                s.endswith(".mp4") for s in os.listdir(sub_path)
                            ):
                                cams.append(sub)
            cams = sorted(list(set(cams)))

            for cam in cams:
                # Try chunk path
                vid_path = os.path.join(
                    video_dir, chunk, cam, f"episode_{ep_idx_str}.mp4"
                )
                if not os.path.exists(vid_path):
                    # Try direct path
                    vid_path = os.path.join(video_dir, cam, f"episode_{ep_idx_str}.mp4")

                if os.path.exists(vid_path):
                    if DECORD_AVAILABLE:
                        try:
                            vr = VideoReader(vid_path, ctx=cpu(0))
                            if idx < len(vr):
                                frame = vr[idx].asnumpy()
                                img = Image.fromarray(frame)
                                images.append(img)
                        except:
                            pass

        # Subtask ID mapping
        gt_text = "Unknown"
        if dataset_type.lower() == "subtask":
            sub_id = row.get("subtask_annotation", [None])
            if isinstance(sub_id, (list, np.ndarray)):
                if len(sub_id) > 0:
                    sub_id = sub_id[0]
                else:
                    sub_id = None

            if sub_id is not None:
                map_file = os.path.join(
                    ds_path, "annotations", "subtask_annotations.jsonl"
                )
                mapped = False
                if os.path.exists(map_file):
                    try:
                        int_id = int(sub_id)
                        with open(map_file, "r") as f:
                            for line in f:
                                d = json.loads(line)
                                if d.get("subtask_index") == int_id:
                                    gt_text = f"{sub_id} ({d.get('subtask')})"
                                    mapped = True
                                    break
                    except:
                        pass

                if not mapped:
                    gt_text = str(sub_id)
        elif dataset_type.lower() == "action":
            act = row.get("action", None)
            if act is not None:
                gt_text = "Action Vector Present"

        # Determine Action Dimension and Load Chunk
        action_dim = None
        gt_action_chunk = None

        if dataset_type == "action":
            # Try to load chunk of 16 frames
            # Match training logic exactly
            chunk_size = 16
            end_idx = idx + chunk_size

            # Get slice
            rows = df.iloc[idx:end_idx]

            # Extract actions
            actions = []
            for _, r in rows.iterrows():
                a = r.get("action")
                if a is not None:
                    if isinstance(a, np.ndarray):
                        actions.append(a)
                    else:
                        # Try to parse list/string
                        try:
                            if isinstance(a, list):
                                actions.append(np.array(a))
                            elif isinstance(a, str):
                                # simple parse attempt
                                import ast

                                actions.append(np.array(ast.literal_eval(a)))
                        except:
                            pass

            if actions:
                # Pad if short
                while len(actions) < chunk_size:
                    actions.append(actions[-1])

                gt_action_chunk = np.array(actions)
                if len(gt_action_chunk.shape) == 2:
                    action_dim = gt_action_chunk.shape[1]

        return {
            "images": images,
            "text": instruction,
            "state": state_str,
            "ground_truth": gt_text,
            "gt_action_chunk": gt_action_chunk,
            "dataset_type": dataset_type,
            "action_dim": action_dim,
            "dataset_name": dataset_name,  # Added to carry stats key
        }

    def save_debug_images(self, sample):
        """Save images to a debug folder for verification"""
        out_dir = "debug_inference_images"
        os.makedirs(out_dir, exist_ok=True)

        saved_paths = []
        for i, img in enumerate(sample["images"]):
            path = os.path.join(out_dir, f"sample_{sample['dataset_type']}_{i}.jpg")
            img.save(path)
            saved_paths.append(path)
        return saved_paths

    def predict(self, sample):
        print("\n" + "=" * 60)
        print(f"INPUT DATA DISPLAY")
        print("=" * 60)

        # Save images for user inspection
        img_paths = self.save_debug_images(sample)
        print(f"Start State Images: {len(sample['images'])}")
        for p in img_paths:
            print(f"  - Saved to: {p}")

        print("-" * 60)
        print(f'INSTRUCTION: "{sample["text"]}"')
        print("-" * 60)

        if sample["state"]:
            print(f"ROBOT STATE (Normalized 0-255):\n{sample['state'][:100]}...")
        else:
            print("ROBOT STATE: None")

        print("-" * 60)
        print(f"GROUND TRUTH: {sample['ground_truth']}")

        # ---------------------------------------------------------
        # Ground Truth Action Presentation (Fast Token ID)
        # ---------------------------------------------------------
        gt_fast_ids = []
        if (
            sample["dataset_type"] == "action"
            and sample["gt_action_chunk"] is not None
            and self.action_processor
        ):
            try:
                # 1. Normalize GT chunk using industry stats
                stats = self.stats.get(sample["dataset_name"], {})
                norm_chunk = self._normalize_data(
                    sample["gt_action_chunk"], stats, "action"
                )

                # 2. Encode to Fast IDs
                # We reuse the logic from data_loader_v2: encode to string then to BPE IDs
                action_str_raw = self.action_processor.encode_to_string(norm_chunk)[0]
                bpe_ids = self.action_processor.bpe_tokenizer.encode(
                    action_str_raw, add_special_tokens=False
                )
                # These are the "Fast Tokens"
                gt_fast_ids = bpe_ids
                print(f"GROUND TRUTH ACTION (Fast Tokens): {gt_fast_ids}")
            except Exception as e:
                print(f"Failed to encode ground truth actions: {e}")

        print("=" * 60 + "\n")

        # Construct Prompt
        prompt = sample["text"]
        if sample["dataset_type"] == "subtask":
            prompt += " [Robot subtask]"
        if sample["state"]:
            prompt += f" state : {sample['state']}"
        if sample["dataset_type"] == "action":
            prompt += " [Robot action]"

        # Prepare Inputs
        content = []
        for img in sample["images"]:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Patch vision tokens
        if sample["images"] and "<|vision_start|>" not in text:
            prefix = "".join(
                ["<|vision_start|><|image_pad|><|vision_end|>"] * len(sample["images"])
            )
            text = prefix + text

        inputs = self.processor(
            text=[text],
            images=sample["images"] if sample["images"] else None,
            padding=True,
            return_tensors="pt",
        )

        inputs = inputs.to(self.device)

        # Cast to bfloat16
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        if "image_embeds" in inputs:
            inputs["image_embeds"] = inputs["image_embeds"].to(torch.bfloat16)

        # --- INTERMEDIATE EMBEDDING COMPARISON ---
        if "pixel_values" in inputs:
            print("\n" + "=" * 60)
            print("RUNNING EMBEDDING A/B TEST (float32 -> bfloat16)")
            print("=" * 60)

            # 1. Start with float32 pixel values
            pixel_values_fp32 = inputs["pixel_values"].to(torch.float32)

            with torch.no_grad():
                vision_conv3d = getattr(
                    self.model_conv3d, "model", self.model_conv3d
                ).visual
                vision_linear = getattr(
                    self.model_linear, "model", self.model_linear
                ).visual

                # 2. Temporarily cast weights to float32
                vision_conv3d.patch_embed.to(torch.float32)
                vision_linear.patch_embed.to(torch.float32)

                # 3. Perform high-precision math
                embeds_conv3d_fp32 = vision_conv3d.patch_embed(pixel_values_fp32)
                embeds_linear_fp32 = vision_linear.patch_embed(pixel_values_fp32)

                # 4. Downcast results back to bfloat16
                embeds_conv3d = embeds_conv3d_fp32.to(torch.bfloat16)
                embeds_linear = embeds_linear_fp32.to(torch.bfloat16)

                # 5. Restore model weights back to bfloat16 for generation
                vision_conv3d.patch_embed.to(torch.bfloat16)
                vision_linear.patch_embed.to(torch.bfloat16)

            print(f"Conv3d Embeddings Shape: {embeds_conv3d.shape}")
            print(f"Linear Embeddings Shape: {embeds_linear.shape}")

            exact_match = torch.equal(embeds_conv3d, embeds_linear)
            embeds_match = torch.allclose(
                embeds_conv3d, embeds_linear, atol=1e-4, rtol=1e-4
            )
            max_diff = torch.max(torch.abs(embeds_conv3d - embeds_linear)).item()
            mean_diff = torch.mean(torch.abs(embeds_conv3d - embeds_linear)).item()

            print(f"Exact Bit-for-Bit Match: {'YES' if exact_match else 'NO'}")
            print(f"Embeddings Match (atol=1e-4): {'YES' if embeds_match else 'NO'}")
            print(f"Max Absolute Difference: {max_diff:.8f}")
            print(f"Mean Absolute Difference: {mean_diff:.8f}")

        print("\n" + "=" * 60)
        print("RUNNING GENERATION A/B TEST")
        print("=" * 60)

        # Pass 1: Conv3d
        print("Running Pass 1 (Default Conv3d)...")
        with torch.no_grad():
            generated_ids_conv3d = self.model_conv3d.generate(
                **inputs,
                max_new_tokens=128,  # Enough for actions
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        # Pass 2: Linear GEMM
        print("Running Pass 2 (Linear GEMM)...")
        with torch.no_grad():
            generated_ids_linear = self.model_linear.generate(
                **inputs,
                max_new_tokens=128,  # Enough for actions
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )

        # Decode
        prompt_len = inputs.input_ids.shape[1]
        out_ids_conv3d = generated_ids_conv3d[0][prompt_len:]
        out_ids_linear = generated_ids_linear[0][prompt_len:]

        print("\n[A/B TEST RESULTS]")
        is_match = torch.equal(out_ids_conv3d, out_ids_linear)
        print(f"Outputs Identical: {'YES' if is_match else 'NO'}")

        if not is_match:
            print(f"Conv3d Output Length: {len(out_ids_conv3d)}")
            print(f"Linear Output Length: {len(out_ids_linear)}")
            min_len = min(len(out_ids_conv3d), len(out_ids_linear))
            diffs = (out_ids_conv3d[:min_len] != out_ids_linear[:min_len]).sum().item()
            print(f"Differences in first {min_len} tokens: {diffs}")

        # Check if output looks like Action Tokens (High IDs)
        # Even if type is 'subtask', model might output actions.
        MAPPING_ANCHOR = self.mapping_anchor

        def decode_output(out_ids):
            is_action_output = False
            action_token_count = 0
            for q_id in out_ids:
                if (MAPPING_ANCHOR - 4096) <= q_id.item() <= MAPPING_ANCHOR:
                    action_token_count += 1

            if len(out_ids) > 0 and (action_token_count / len(out_ids)) > 0.5:
                is_action_output = True

            decoded_output = "N/A"

            if (
                sample["dataset_type"] == "action" or is_action_output
            ) and self.action_processor:
                # 1. Reverse Mapping Logic (Qwen -> Fast)
                fast_ids = []
                anchor = self.mapping_anchor
                for q_id in out_ids:
                    q_id = q_id.item()
                    fast_id = anchor - q_id

                    if (
                        0 <= fast_id < 8192
                    ):  # BPE Vocab size is usually around 1024-4096
                        fast_ids.append(fast_id)
                    else:
                        if len(fast_ids) > 0:
                            break

                if fast_ids:
                    decoded_output = f"Fast IDs (Raw Action Tokens):\n{fast_ids}"
                else:
                    decoded_output = "No valid action tokens found."
                    raw_text = self.processor.decode(out_ids, skip_special_tokens=True)
                    decoded_output += f"\nRaw Output: {raw_text}"

            else:
                decoded_output = self.processor.decode(
                    out_ids, skip_special_tokens=True
                )

            return decoded_output

        out_conv3d_str = decode_output(out_ids_conv3d)
        out_linear_str = decode_output(out_ids_linear)

        print(f"\nPREDICTION (Conv3d): {out_conv3d_str}")
        print(f"PREDICTION (Linear GEMM): {out_linear_str}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, required=True, help="Dataset Name (e.g. RoboTwin)"
    )
    parser.add_argument(
        "--type", type=str, default="action", choices=["action", "subtask", "web"]
    )
    parser.add_argument(
        "--split", type=str, default="all", choices=["train", "val", "all"]
    )
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/checkpoint-18500"
    )

    args = parser.parse_args()

    # Resolve Checkpoint
    ckpt = args.checkpoint
    if not os.path.exists(ckpt):
        ckpt = f"/mnt/3466ADC766AD8A66/1. QWEN_pretraining/QWEN_model_final/{args.checkpoint}"

    pipeline = InferencePipeline(ckpt)
    sample = pipeline.load_random_sample(
        args.dataset, args.type, args.split, args.val_ratio
    )

    if sample:
        pipeline.predict(sample)
    else:
        print("Failed to load sample.")
