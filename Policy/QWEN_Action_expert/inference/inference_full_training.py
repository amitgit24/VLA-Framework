#!/usr/bin/env python3
import os
import argparse
import random
import sys
import numpy as np
import pandas as pd
from PIL import Image
import torch

# Add the src folder to the python path so imports resolve
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from policy_full_training import Qwen3RobotPolicyKI
from data._gripper_convention import canonicalise, action_column_name, state_column_name

def find_parquet_files(data_dir):
    """Recursively find all parquet files in the data directory."""
    all_files = []
    if not os.path.exists(data_dir):
        return all_files
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".parquet"):
                all_files.append(os.path.join(root, f))
    return sorted(all_files)

def get_random_sample(dataset_root, dataset_name):
    """
    Picks a random parquet file, a random frame, and extracts:
    images, instruction, state (canonicalised).
    """
    data_dir = os.path.join(dataset_root, "data")
    images_dir = os.path.join(dataset_root, "images")
    
    parquet_files = find_parquet_files(data_dir)
    if not parquet_files:
        raise ValueError(f"No .parquet files found in {data_dir}")

    while True:
        # 1. Pick a random parquet file
        fp = random.choice(parquet_files)
        try:
            df = pd.read_parquet(fp)
            frames = df.to_dict(orient="records")
            if not frames:
                continue
                
            # 2. Pick a random frame (leaving room for a chunk of 30 if we wanted to verify against GT)
            frame_idx = random.randint(0, max(0, len(frames) - 31))
            frame_data = frames[frame_idx]
            
            # Extract metadata and instruction
            episode_stem = os.path.splitext(os.path.basename(fp))[0]
            rel = os.path.relpath(fp, data_dir)
            chunk_name = rel.split(os.sep)[0] if os.sep in rel else ""
            
            instruction = frame_data.get("instruction", "Do the task.")
            if isinstance(instruction, (list, np.ndarray)):
                instruction = instruction[0] if len(instruction) > 0 else "Do the task."
            instruction = str(instruction)
            
            # Extract and canonicalize state (using action_column_name to match training delta base)
            state_col = action_column_name(dataset_name)
            raw_state = frame_data.get(state_col, None)
            if raw_state is None:
                print(f"Frame {frame_idx} in {fp} is missing {state_col}. Retrying...")
                continue
                
            # Parse list/str to numpy
            if isinstance(raw_state, str):
                import ast
                raw_state = np.array(ast.literal_eval(raw_state), dtype=np.float32)
            else:
                raw_state = np.array(raw_state, dtype=np.float32)
                
            state_canonical = canonicalise(raw_state, dataset_name)
            if state_canonical is None:
                continue

            # 3. Find images
            # Discover available cameras in the images dir
            cameras = []
            if os.path.exists(images_dir):
                for entry in os.listdir(images_dir):
                    ep = os.path.join(images_dir, entry)
                    if os.path.isdir(ep):
                        cameras.append(entry)
            cameras = sorted(cameras)
            
            if not cameras:
                print(f"No cameras found in {images_dir}. Retrying...")
                continue
                
            images = []
            for cam in cameras:
                frame_filename = f"frame_{frame_idx:06d}.jpg"
                candidates = [
                    os.path.join(images_dir, cam, chunk_name, episode_stem, frame_filename),
                    os.path.join(images_dir, cam, episode_stem, frame_filename),
                ]
                
                loaded = False
                for p in candidates:
                    if os.path.exists(p):
                        try:
                            img = Image.open(p).convert("RGB")
                            img.load()
                            images.append(img)
                            loaded = True
                            break
                        except Exception as e:
                            pass
                if not loaded:
                    # Fallback to black image if missing
                    images.append(Image.new("RGB", (336, 336), color="black"))
                    
            return images, instruction, state_canonical, episode_stem, frame_idx

        except Exception as e:
            print(f"Error processing {fp}: {e}. Retrying...")

def main():
    parser = argparse.ArgumentParser(description="KI Inference Pipeline Evaluator")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory (must contain config.json, tokenizer files, model*.safetensors, action_expert.pth, mixed_transform.pth)")
    parser.add_argument("--dataset_root", type=str, required=True, help="Path to the dataset root (e.g. /path/to/Robotwin)")
    parser.add_argument("--dataset_name", type=str, required=True, help="Canonical name of dataset (e.g. Robotwin, Split_aloha_dataset)")
    parser.add_argument("--embodiment_id", type=int, default=0, help="Embodiment ID for correlation matrices")
    parser.add_argument("--stats_dir", type=str, default=None, help="Path to directory containing action_mu.npy, action_sigma.npy (default: dataset_root/norm_stats_delta)")
    parser.add_argument("--cholesky_path", type=str, default=None, help="Path to the per-embodiment cholesky matrix .npy file")
    parser.add_argument("--num_expert_layers", type=int, default=None, help="Number of expert layers")
    parser.add_argument("--cholesky_shrink_beta", type=float, default=0.5, help="Cholesky shrink beta")
    parser.add_argument("--use_linear_patch", action="store_true", help="Use linear patch for vision")
    args = parser.parse_args()

    stats_dir = args.stats_dir
    if stats_dir is None:
        stats_dir = os.path.join(args.dataset_root, "norm_stats_delta")

    cholesky_dict = None
    if args.cholesky_path:
        # Load single specific cholesky path mapped to the provided dataset name/embodiment
        # Notice we map it to dataset_name string, which will be stored at index 0 
        # meaning we should query predict with embodiment_id=0
        cholesky_dict = {args.dataset_name: args.cholesky_path}
        # Force query embodiment id to 0 since we only loaded one matrix
        query_embodiment_id = 0 
    else:
        # Fallback query id
        query_embodiment_id = args.embodiment_id

    print("="*60)
    print("KI Joint Training - Random Inference Evaluator")
    print("="*60)
    print(f"Dataset Root : {args.dataset_root}")
    print(f"Dataset Name : {args.dataset_name}")
    print(f"Embodiment ID: {query_embodiment_id}")
    print(f"Stats Dir    : {stats_dir}")
    print("="*60)

    # 1. Initialize Policy
    print("\nInitializing Qwen3RobotPolicyKI...")
    policy = Qwen3RobotPolicyKI(
        checkpoint_path=args.checkpoint,
        stats_dir=stats_dir,
        embodiment_cholesky_paths=cholesky_dict,
        cholesky_shrink_beta=args.cholesky_shrink_beta,
        use_linear_patch=args.use_linear_patch,
        num_expert_layers=args.num_expert_layers,
    )

    # 2. Extract random sample from the dataset
    print("\nExtracting random sample...")
    images, instruction, state, ep_stem, f_idx = get_random_sample(args.dataset_root, args.dataset_name)
    
    print(f"Picked Episode : {ep_stem}")
    print(f"Picked Frame   : {f_idx}")
    print(f"Instruction    : {instruction}")
    print(f"State (Shape)  : {state.shape}")
    print(f"Num Cameras    : {len(images)}")
    
    # 3. Predict Subtask & Actions
    print("\nRunning Inference Pipeline (Prediction & Denormalization)...")
    policy.reset()
    
    # Passing the embodiment_id directly queries the loaded Cholesky stack, uses FM model
    # to output normalized deltas, and denormalizes them back to absolute space cleanly.
    predicted_actions, predicted_subtask = policy.predict(
        images=images,
        instruction=instruction,
        state=state,
        embodiment_id=query_embodiment_id
    )

    # 4. Output Results
    print("="*60)
    print(f"[PREDICTED SUBTASK]: {predicted_subtask}")
    print("="*60)
    print(f"[PREDICTED ACTIONS] Shape: {predicted_actions.shape}")
    print("First 3 predicted steps (Absolute format):")
    for i in range(min(3, predicted_actions.shape[0])):
        step_arr = np.array2string(predicted_actions[i], precision=4, suppress_small=True, separator=', ')
        print(f" Step {i}: {step_arr}")
    print("...")

if __name__ == "__main__":
    main()
