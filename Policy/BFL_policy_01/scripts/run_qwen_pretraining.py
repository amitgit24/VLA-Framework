#!/usr/bin/env python3
"""
Pure QWEN Pretraining — Python entry point
==========================================
Reads a named config from src/configs/qwen_pretraining_config.py and calls
src/train_qwen_pretraining.py:train() with an equivalent argparse.Namespace.

src/train_qwen_pretraining.py is NOT modified (except one import line renamed
from 'dataset' → 'dataset_qwen_pretraining' to avoid collision with src/dataset.py).

Launch (single GPU):
    python scripts/run_qwen_pretraining.py --config-name pretrain_debug

Launch (multi-GPU via accelerate):
    accelerate launch --config_file configs/accelerate_config.yaml \
        --num_processes 2 scripts/run_qwen_pretraining.py --config-name pretrain_mixed

Override any config field at the command line:
    accelerate launch ... scripts/run_qwen_pretraining.py \
        --config-name pretrain_mixed \
        --override max_steps=1000 use_wandb=False

List all available configs:
    python scripts/run_qwen_pretraining.py --list
"""

import argparse
import dataclasses
import importlib.util
import os
import sys


# ---------------------------------------------------------------------------
# Resolve project paths — everything now lives under src/
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPTS_DIR)
_SRC_DIR     = os.path.join(_PROJECT_DIR, "src")


def _load_module(name: str, abs_path: str):
    """Load a Python file by absolute path."""
    spec = importlib.util.spec_from_file_location(name, abs_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Config module loaded by explicit file path.
_qwen_pretraining_config = _load_module(
    "qwen_pretraining_config",
    os.path.join(_SRC_DIR, "configs", "qwen_pretraining_config.py"),
)
get_config   = _qwen_pretraining_config.get_config
list_configs = _qwen_pretraining_config.list_configs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Launch pure QWEN pretraining from a named config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config-name", "-c",
        metavar="NAME",
        help="Name of the config to run (see src/configs/qwen_pretraining_config.py).",
    )
    p.add_argument(
        "--list", "-l",
        action="store_true",
        help="Print all available config names and exit.",
    )
    p.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override one or more config fields. Example: max_steps=1000 batch_size=4",
    )
    return p.parse_args()


def _env_overrides(prefix: str, config) -> list:
    """Read env vars with the given prefix and return as KEY=VALUE override strings.
    e.g. QP_max_steps=1000  →  ['max_steps=1000']
    """
    field_names = {f.name for f in dataclasses.fields(config)}
    overrides = []
    for env_key, env_val in os.environ.items():
        if env_key.startswith(prefix) and env_val:
            field = env_key[len(prefix):]
            if field in field_names:
                overrides.append(f"{field}={env_val}")
    return overrides


def _apply_overrides(config, overrides: list):
    if not overrides:
        return config

    field_map = {f.name: f for f in dataclasses.fields(config)}
    replacements = {}

    for kv in overrides:
        if "=" not in kv:
            raise ValueError(f"--override: expected KEY=VALUE, got '{kv}'")
        key, _, raw = kv.partition("=")
        key = key.strip()
        raw = raw.strip()

        if key not in field_map:
            raise ValueError(
                f"--override: '{key}' is not a field of PretrainConfig.\n"
                f"Valid fields: {sorted(field_map)}"
            )

        if raw.lower() == "none":
            replacements[key] = None
        elif raw.lower() in ("true", "false"):
            replacements[key] = raw.lower() == "true"
        else:
            coerced = raw
            for cast in (int, float):
                try:
                    coerced = cast(raw)
                    break
                except ValueError:
                    pass
            replacements[key] = coerced

    return dataclasses.replace(config, **replacements)


def main():
    cli = _parse_args()

    if cli.list:
        print("Available Pretrain configs:")
        for name in list_configs():
            print(f"  {name}")
        sys.exit(0)

    if not cli.config_name:
        print("Error: --config-name is required. Use --list to see available configs.")
        sys.exit(1)

    config  = get_config(cli.config_name)
    env_ov  = _env_overrides("QP_", config)   # env/qwen_pretrain.env  (lower priority)
    config  = _apply_overrides(config, env_ov)
    config  = _apply_overrides(config, cli.override)  # CLI wins

    print("=" * 60)
    print(f"QWEN Pretraining  |  config: {config.name}")
    print(f"  model   : {config.model_path}")
    print(f"  data    : {config.data_path}")
    print(f"  output  : {config.output_dir}")
    print(f"  steps   : {config.max_steps}  |  batch: {config.batch_size} x {config.gradient_accumulation_steps}")
    print(f"  lr      : {config.learning_rate}")
    if env_ov:
        print(f"  env overrides: {env_ov}")
    if cli.override:
        print(f"  cli overrides: {cli.override}")
    print("=" * 60)

    # train_qwen_pretraining.py imports torch + all training deps — loaded here so
    # --list works in any Python env without the training stack installed.
    # sys.path must include src/ for train_qwen_pretraining's own internal imports.
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    _train_module = _load_module(
        "train_qwen_pretraining",
        os.path.join(_SRC_DIR, "train_qwen_pretraining.py"),
    )
    train_fn = _train_module.train

    args = argparse.Namespace(**dataclasses.asdict(config))
    train_fn(args)


if __name__ == "__main__":
    main()
