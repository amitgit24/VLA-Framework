"""Shared helpers for WebDataset-style tar loaders.

Ported from /data/post_training/QWEN_Pretraining_Final/src/dataset.py
(`is_markup_data`, `check_ext`, the P1/P2/P3 conversation builder).

Both `src/data/joint_dataset.py::WebDataset` and
`src/data/full_training_dataset.py::KIWebDataset` iterate tars using these helpers so the
web-sample schema stays identical between the two trainers.
"""

import io
import json
import os
import tarfile
from typing import Iterator, List, Optional, Tuple

from PIL import Image


# Child-relative weights for the 7 web datasets under Dataset_web/.
# These are normalized inside MixedJointDataset so callers only need to ensure
# the mapping reflects the desired proportions within the web slice.
WEB_CHILD_WEIGHTS = {
    "Cambrian_Dataset":        0.33,
    "Vqa_Dataset":             0.18,
    "Capsfusion_Dataset":      0.12,
    "Pixmo_Dataset_2_caption": 0.10,
    "openimages_Dataset":      0.10,
    "Coco_Dataset":            0.08,
    "Pixmo_dataset":           0.09,  # on-disk name is lowercase `d`
}


_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", "jpg", "jpeg", "png", "webp")
_JSON_EXTS = (".json", "json")
_TXT_EXTS = (".txt", "txt")


def is_markup_data(data: bytes) -> bool:
    """Return True when bytes look like HTML/XML/JSON-error masquerading as an image.

    S3 bucket-error pages and similar text payloads get tarred in with image
    extensions; this filter keeps them out of the training stream.
    """
    if not data:
        return False

    if data.startswith(b"\xff\xd8"):
        return False
    if data.startswith(b"\x89PNG"):
        return False
    if data.startswith(b"RIFF") and len(data) > 12 and data[8:12] == b"WEBP":
        return False

    chunk = data[:1024].lstrip(b"\xef\xbb\xbf\xff\xfe\x00\x00\xfe\xff \t\r\n")
    if not chunk:
        return False
    chunk_lower = chunk.lower()
    signatures = (
        b"<!doctype", b"<html", b"<svg", b"<?xml", b"<head", b"<meta",
        b"<body", b"<div", b"<p", b"<script",
        b'"error":', b'"status":', b'"message":',
        b"the specified bucket", b"the specified key", b"access denied",
    )
    return any(sig in chunk_lower for sig in signatures)


def check_ext(name: str, extensions) -> bool:
    """Tolerant extension match for WebDataset keys.

    Matches plain `foo.jpg`, double `foo.jpg.jpg`, and `_1/_2/_3` suffixes
    (e.g. Cambrian's duplicate shards) without needing exact keys.
    """
    if name in extensions:
        return True
    for ext in extensions:
        if name.endswith(ext):
            return True
        for suffix in ("_1", "_2", "_3"):
            if suffix in name and name.split(suffix)[0].endswith(ext):
                return True
    return False


def find_tar_shards(directory: str, include_extracted: bool = False) -> List[str]:
    """Return sorted `*.tar` paths under `directory` (recursive).

    Excludes `data-*` subdirectories unless `include_extracted=True` — those
    hold already-extracted shards (e.g. Capsfusion_Dataset/data-000000) and are
    not tars.
    """
    matches = []
    if not os.path.exists(directory):
        return matches
    for root, dirs, files in os.walk(directory):
        if not include_extracted:
            dirs[:] = [d for d in dirs if not d.startswith("data-")]
        for f in files:
            if f.lower().endswith(".tar"):
                matches.append(os.path.join(root, f))
    return sorted(matches)


def iter_tar_grouped_samples(path: str) -> Iterator[dict]:
    """Yield `{__key__, <ext>: bytes, ...}` samples from a tar, grouping by basename.

    Unlike `wds.tarfile_to_samples`, this does not require paired entries
    (e.g. `{id}.jpg` + `{id}.json`) to be adjacent in the archive. Coco's
    tars list every jpg before every json, and Pixmo_dataset interleaves
    entries randomly — both layouts break the adjacency-based pairing,
    causing samples to arrive missing their JSON half.

    Passes over the tar twice: (1) collect tarfile `members` into a
    `stem -> {ext: member}` map (member metadata is small; bytes are not
    read here), (2) for each grouped stem, read bytes on demand and yield
    a WebDataset-shaped sample dict. Skips directory entries and unreadable
    files.
    """
    try:
        tf = tarfile.open(path, mode="r")
    except Exception:
        return

    try:
        groups: dict = {}
        for m in tf:
            if not m.isfile():
                continue
            name = os.path.basename(m.name)
            stem, dot, ext = name.partition(".")
            if not dot:
                continue
            groups.setdefault(stem, {})[ext.lower()] = m

        for stem, members in groups.items():
            sample = {"__key__": stem, "__url__": path}
            for ext, m in members.items():
                try:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    sample[ext] = fobj.read()
                except Exception:
                    continue
            yield sample
    finally:
        tf.close()


def extract_sample_payload(sample: dict) -> Tuple[Optional[bytes], dict, str]:
    """Walk one WebDataset sample dict and pull out (image_bytes, json_data, caption).

    sample is `{"__key__": ..., "jpg": bytes, "json": bytes, ...}` produced by
    `wds.tarfile_to_samples()`. Returns:
      - image_bytes: first non-markup image payload, or None if missing/bad.
      - json_data:   parsed JSON dict, or {} if missing/unparseable.
      - caption:     raw `.txt` body (utf-8 decoded), or "".
    """
    image_bytes: Optional[bytes] = None
    json_data: dict = {}
    caption: str = ""

    for k, v in sample.items():
        if k.startswith("__"):
            continue
        lk = k.lower()

        if check_ext(lk, _IMAGE_EXTS):
            if not is_markup_data(v):
                image_bytes = v
        elif check_ext(lk, _JSON_EXTS):
            try:
                json_data = json.loads(v.decode("utf-8"))
            except Exception:
                pass
        elif check_ext(lk, _TXT_EXTS):
            try:
                caption = v.decode("utf-8")
            except Exception:
                pass

    return image_bytes, json_data, caption


def build_web_conversation(json_data: dict, caption: str) -> list:
    """Priority-ordered conversation builder for web samples.

    Output shape matches Qwen's chat template:
      [{"role": "user",      "content": [{"type": "image", "image": None}, {"type": "text", ...}]},
       {"role": "assistant", "content": [{"type": "text", ...}]}]

    Priority:
      P1. `conversations` (LLaVA/ShareGPT) — multi-turn, strip `<image>` placeholder.
      P2. `instruction` + `output` (Alpaca/Cambrian/Vqa) — single turn.
      P3. `caption` fallback (txt body or json caption/text/description).

    Returns [] when no priority yields a usable conversation.
    """
    convs_raw = json_data.get("conversations")
    if isinstance(convs_raw, list) and convs_raw and \
            isinstance(convs_raw[0], dict) and convs_raw[0].get("from") == "human":
        first_text = str(convs_raw[0].get("value", "")).replace("<image>", "").strip()
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": None},
                    {"type": "text", "text": first_text},
                ],
            }
        ]
        for turn in convs_raw[1:]:
            if not isinstance(turn, dict):
                continue
            role = "assistant" if turn.get("from") == "gpt" else "user"
            conversation.append({
                "role": role,
                "content": [{"type": "text", "text": str(turn.get("value", ""))}],
            })
        return conversation

    if "instruction" in json_data and "output" in json_data:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": None},
                    {"type": "text", "text": str(json_data["instruction"])},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(json_data["output"])}],
            },
        ]

    cap = caption or json_data.get("caption") or json_data.get("text") \
        or json_data.get("description")
    if cap:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": None},
                    {"type": "text", "text": "Describe this image."},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(cap)}],
            },
        ]

    return []


def load_image_from_bytes(image_bytes: bytes, thumbnail_max: int = 336) -> Optional[Image.Image]:
    """Decode bytes to an RGB PIL image, downscaled so max(W, H) <= thumbnail_max.

    Returns None if decoding fails.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        if max(w, h) > thumbnail_max:
            image.thumbnail((thumbnail_max, thumbnail_max), Image.Resampling.LANCZOS)
        return image
    except Exception:
        return None
