#!/usr/bin/env python3
"""
Joint / Frozen-VLM Training — Python entry point
=================================================
Reads a named config from src/configs/action_training_config.py and calls
src/train.py:train() with an equivalent argparse.Namespace.

src/train.py is NOT modified.

Launch (single GPU):
    python scripts/run_action_training.py --config-name joint_debug

Launch (multi-GPU via accelerate):
    accelerate launch --config_file configs/accelerate_config.yaml \
        --num_processes 2 scripts/run_action_training.py --config-name qwen_frozen_action_training

Override any config field at the command line:
    accelerate launch ... scripts/run_action_training.py \
        --config-name qwen_frozen_action_training \
        --override max_steps=5000 use_wandb=False

List all available configs:
    python scripts/run_action_training.py --list
"""

import argparse
import dataclasses
import importlib.util
import os
import sys


# ---------------------------------------------------------------------------
# Resolve project paths
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPTS_DIR)
_SRC_DIR     = os.path.join(_PROJECT_DIR, "src")


def _load_module(name: str, rel_path: str):
    """Load a Python file by path, bypassing sys.path."""
    abs_path = os.path.join(_PROJECT_DIR, rel_path)
    spec = importlib.util.spec_from_file_location(name, abs_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Config module loaded by explicit file path — no sys.path manipulation needed.
_action_training_config = _load_module("action_training_config",  "src/configs/action_training_config.py")
get_config    = _action_training_config.get_config
list_configs  = _action_training_config.list_configs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Launch joint / frozen-VLM training from a named config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config-name", "-c",
        metavar="NAME",
        help="Name of the config to run (see src/configs/action_training_config.py).",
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
        help="Override one or more config fields. Example: max_steps=1000 freeze_vlm=False",
    )
    return p.parse_args()


def _env_overrides(prefix: str, config) -> list:
    """Read env vars with the given prefix and return as KEY=VALUE override strings.
    e.g. AT_max_steps=5000  →  ['max_steps=5000']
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
                f"--override: '{key}' is not a field of JointTrainConfig.\n"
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
        print("Available Joint configs:")
        for name in list_configs():
            print(f"  {name}")
        sys.exit(0)

    if not cli.config_name:
        print("Error: --config-name is required. Use --list to see available configs.")
        sys.exit(1)

    config  = get_config(cli.config_name)
    env_ov  = _env_overrides("AT_", config)   # env/action_training.env  (lower priority)
    config  = _apply_overrides(config, env_ov)
    config  = _apply_overrides(config, cli.override)  # CLI wins

    mode = "frozen VLM" if config.freeze_vlm else "full joint"
    print("=" * 60)
    print(f"Joint Training ({mode})  |  config: {config.name}")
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

    # src/train_action_training.py imports torch + all training deps — loaded here so --list
    # works in any Python env without the training stack installed.
    # sys.path must include src/ for train_action_training.py's own internal imports.
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    _train_module = _load_module("train_action_training", "src/train_action_training.py")
    train_fn = _train_module.train

    args = argparse.Namespace(**dataclasses.asdict(config))
    train_fn(args)


if __name__ == "__main__":
    main()
