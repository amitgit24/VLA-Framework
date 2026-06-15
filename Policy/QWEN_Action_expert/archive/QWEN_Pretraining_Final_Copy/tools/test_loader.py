import os
import sys
from PIL import Image

# Add post_training/src to path
sys.path.append(os.path.abspath("post_training/src"))

from data.dataset import UnifiedActionDataset


# Mock processor
class MockProcessor:
    def __init__(self):
        self.tokenizer = self

    def encode(self, text, add_special_tokens=False):
        return [0]

    def __call__(self, text, images, **kwargs):
        return {"input_ids": [[0]], "attention_mask": [[0]]}

    def apply_chat_template(
        self, conversation, tokenize=False, add_generation_prompt=False
    ):
        return "test"


# Test loader
try:
    processor = MockProcessor()
    root_dir = "post_training/post_training_datasets/RoboTwin"
    dataset = UnifiedActionDataset(
        root_dir=root_dir, processor=processor, chunk_size=50
    )
    print("Items found:", len(dataset.items))
    print("First 5 items:", dataset.items[:5])
except Exception as e:
    print(e)
