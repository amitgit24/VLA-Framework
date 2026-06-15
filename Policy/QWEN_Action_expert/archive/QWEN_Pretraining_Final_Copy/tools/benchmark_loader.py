import time
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from dataset import ProcessedIterableDataset
from transformers import AutoProcessor
from tokenizer.action_processor import UniversalActionProcessor


def benchmark():
    print("Loading processor...")
    model_path = (
        "/mnt/3466ADC766AD8A66/1. QWEN_pretraining/QWEN_model_02/Qwen3-VL-2B-Instruct"
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    print("Loading action processor...")
    action_tok_path = os.path.join(os.path.dirname(__file__), "../src/tokenizer")
    action_proc = UniversalActionProcessor.from_pretrained(action_tok_path)

    print("Loading Web Dataset...")
    from dataset import ProcessedWebDataset

    web_path = os.path.join(base_data_path, "Dataset_web", "Cambrian_Dataset")
    ds_web = ProcessedWebDataset(
        root_dir=web_path, processor=processor, max_seq_length=2048
    )
    it = iter(ds_web)
    print("Starting Web Dataset benchmark...")

    start_time = time.time()
    times = []
    for i in range(10):
        t0 = time.time()
        try:
            item = next(it)
        except StopIteration:
            break
        t1 = time.time()
        times.append(t1 - t0)
        print(f"Web Sample {i + 1} loaded in {t1 - t0:.2f} seconds")

    total_time = time.time() - start_time
    print(f"\nAverage time per Web sample: {sum(times) / len(times):.2f} seconds")
    print(f"Total time for 10 samples: {total_time:.2f} seconds")


if __name__ == "__main__":
    benchmark()
