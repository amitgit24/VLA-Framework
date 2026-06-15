"""
FAST Action Tokenizer
=====================
DCT-based action tokenizer ported from the KI training reference repo
(/data/post_training/Qwen_action_expert_full_training/src/utils/fast_tokenizer.py).

Encodes continuous action chunks via:
  1. DCT along the time axis
  2. Quantization + unicode string conversion
  3. BPE tokenization
  4. Mapping to Qwen vocabulary (descending from anchor point)

The pre-trained BPE model + processor_config live in `src/tokenizer/`.
"""

import os
import json
import numpy as np
from scipy.fft import dct, idct
from transformers import PreTrainedTokenizerFast


class FastActionTokenizer:
    """DCT + BPE action tokenizer mapped into Qwen vocabulary space."""

    def __init__(
        self,
        bpe_tokenizer: PreTrainedTokenizerFast,
        scale: float = 10,
        min_token: int = -354,
        anchor_offset: int = 295,
    ):
        self.bpe_tokenizer = bpe_tokenizer
        self.scale = scale
        self.min_token = min_token
        self.anchor_offset = anchor_offset

    @classmethod
    def load(cls, tokenizer_dir: str) -> "FastActionTokenizer":
        config_path = os.path.join(tokenizer_dir, "processor_config.json")
        tokenizer_path = os.path.join(tokenizer_dir, "tokenizer.json")

        scale = 10
        min_token = -354
        anchor_offset = 295
        if os.path.exists(config_path):
            with open(config_path) as f:
                cfg = json.load(f)
            scale = float(cfg.get("scale", 10))
            min_token = int(cfg.get("min_token", -354))
            anchor_offset = int(cfg.get("anchor_offset", 295))

        bpe_tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=tokenizer_path,
            clean_up_tokenization_spaces=False,
        )
        return cls(bpe_tokenizer, scale=scale, min_token=min_token, anchor_offset=anchor_offset)

    def encode_to_qwen_ids(
        self,
        action_chunk: np.ndarray,
        qwen_vocab_size: int = 151936,
        anchor_offset: int = None,
    ) -> list:
        if anchor_offset is None:
            anchor_offset = self.anchor_offset

        if action_chunk.ndim == 2:
            action_chunk = action_chunk[None, ...]

        dct_coeff = dct(action_chunk, axis=1, norm="ortho")
        dct_coeff = np.around(dct_coeff * self.scale)

        coeff_flat = dct_coeff[0].flatten()
        char_codes = np.maximum(coeff_flat - self.min_token, 0).astype(int)
        token_str = "".join(map(chr, char_codes))

        bpe_ids = self.bpe_tokenizer.encode(token_str, add_special_tokens=False)

        mapping_anchor = qwen_vocab_size - 1 - anchor_offset
        qwen_ids = [mapping_anchor - idx for idx in bpe_ids]
        return qwen_ids

    def decode_from_qwen_ids(
        self,
        qwen_ids: list,
        time_horizon: int,
        action_dim: int,
        qwen_vocab_size: int = 151936,
        anchor_offset: int = None,
    ) -> np.ndarray:
        if anchor_offset is None:
            anchor_offset = self.anchor_offset
        mapping_anchor = qwen_vocab_size - 1 - anchor_offset
        bpe_ids = [mapping_anchor - q for q in qwen_ids]

        decoded_str = self.bpe_tokenizer.decode(bpe_ids)
        char_codes = np.array(list(map(ord, decoded_str)))
        dct_coeff = (char_codes + self.min_token).reshape(time_horizon, action_dim)
        action = idct(dct_coeff / self.scale, axis=0, norm="ortho")
        return action
