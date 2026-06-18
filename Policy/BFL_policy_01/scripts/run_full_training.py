#!/usr/bin/env python3
"""
KI Joint Training — Python entry point
=======================================
Reads a named config from src/configs/full_training_config.py and calls
src/train_full_training.py:train() with an equivalent argparse.Namespace.

src/train_full_training.py is NOT modified.

Launch (single GPU):
    python scripts/run_full_training.py --config-name ki_debug

Launch (multi-GPU via accelerate):
    accelerate launch --config_file configs/accelerate_config.yaml \
        --num_processes 2 scripts/run_full_training.py --config-name ki_robotwin_full

Override any config field at the command line:
    accelerate launch ... scripts/run_full_training.py \
        --config-name ki_robotwin_full \
        --override max_steps=5000 use_wandb=False batch_size=2

List all available configs:
    python scripts/run_full_training.py --list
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
_full_training_config   = _load_module("full_training_config",   "src/configs/full_training_config.py")
get_config   = _full_training_config.get_config
list_configs = _full_training_config.list_configs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Launch KI joint training from a named config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config-name", "-c",
        metavar="NAME",
        help="Name of the config to run (see src/configs/full_training_config.py).",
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
        help=(
            "Override one or more config fields.  "
            "Examples: max_steps=1000  use_wandb=False  batch_size=2"
        ),
    )
    return p.parse_args()


def _env_overrides(prefix: str, config) -> list:
    """Read env vars with the given prefix and return as KEY=VALUE override strings.
    e.g. FT_max_steps=5000  →  ['max_steps=5000']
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
    """Parse KEY=VALUE strings and replace matching fields in the frozen dataclass."""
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
                f"--override: '{key}' is not a field of KITrainConfig.\n"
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
        print("Available KI configs:")
        for name in list_configs():
            print(f"  {name}")
        sys.exit(0)

    if not cli.config_name:
        print("Error: --config-name is required. Use --list to see available configs.")
        sys.exit(1)

    config  = get_config(cli.config_name)
    env_ov  = _env_overrides("FT_", config)   # env/full_training.env  (lower priority)
    config  = _apply_overrides(config, env_ov)
    config  = _apply_overrides(config, cli.override)  # CLI wins

    print("=" * 60)
    print(f"KI Training  |  config: {config.name}")
    print(f"  model      : {config.model_path}")
    print(f"  subtask    : {config.subtask_data_root}")
    print(f"  output     : {config.output_dir}")
    print(f"  steps      : {config.max_steps}  |  batch: {config.batch_size} x {config.gradient_accumulation_steps}")
    print(f"  mix        : subtask={config.subtask_weight}  action={config.action_weight}  web={config.web_weight}")
    print(f"  lr(a/v/vlm): {config.lr_action}/{config.lr_vision}/{config.lr_vlm}")
    if env_ov:
        print(f"  env overrides: {env_ov}")
    if cli.override:
        print(f"  cli overrides: {cli.override}")
    print("=" * 60)

    # train_full_training.py imports torch + all training deps — loaded here so --list
    # works in any Python env without the training stack installed.
    # sys.path must include src/ for train_full_training's own internal imports.
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)
    _train_module = _load_module("train_full_training", "src/train_full_training.py")
    train_fn = _train_module.train

    args = argparse.Namespace(**dataclasses.asdict(config))
    train_fn(args)


if __name__ == "__main__":
    main()
