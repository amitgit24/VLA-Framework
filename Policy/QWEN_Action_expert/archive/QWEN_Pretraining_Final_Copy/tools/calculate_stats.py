import os
import glob
import pandas as pd
import numpy as np
import json

data_dir = "/mnt/3466ADC766AD8A66/1. QWEN_pretraining/Pretraining_dataset/Dataset_Subtask/Split_aloha_dataset/data/"
parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))

# Sample files to speed up (e.g., 200 files)
sample_files = parquet_files[::10]
print(f"Processing {len(sample_files)} files...")

all_states = []

for fp in sample_files:
    try:
        df = pd.read_parquet(fp)
        if "observation.state" in df.columns:
            # Extract states
            states = df["observation.state"].tolist()
            # Handle potential string parsing if needed (though it looked like list in previous check)
            parsed_states = []
            for s in states:
                if isinstance(s, (list, np.ndarray)):
                    parsed_states.append(s)

            if parsed_states:
                all_states.extend(parsed_states)
    except Exception as e:
        print(f"Error reading {fp}: {e}")

if not all_states:
    print("No state data found.")
    exit(1)

# Convert to numpy array
all_states_arr = np.array(all_states)
print(
    f"Collected {all_states_arr.shape[0]} state samples with dimension {all_states_arr.shape[1]}"
)

# Calculate p01 and p99
p01 = np.percentile(all_states_arr, 1, axis=0)
p99 = np.percentile(all_states_arr, 99, axis=0)

stats = {
    "Split_aloha_dataset": {
        "state": {
            "p01": p01.tolist(),
            "p99": p99.tolist(),
            "dim": int(all_states_arr.shape[1]),
        }
    }
}

print(json.dumps(stats, indent=4))
