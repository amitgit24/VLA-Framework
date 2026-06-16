"""Interactive setup wizard → writes a dataset config JSON for the pipeline.

Run this first.  It asks about YOUR dataset (format, paths, state/action, images,
instructions, tasks, combined-vs-individual) and writes a validated config that
the rest of the pipeline consumes.  Re-run any time to regenerate; the output
JSON is plain text you can also hand-edit.

Usage:
  python 0_setup_wizard.py                       # interactive → my_dataset_config.json
  python 0_setup_wizard.py --out my_cfg.json
"""

from __future__ import annotations

import argparse

from config_schema import (
    ACTION_CONVENTIONS,
    INSTRUCTION_MODES,
    OUTPUT_MODES,
    SUPPORTED_FORMATS,
    CameraSpec,
    DatasetConfig,
)


# ── prompt helpers ────────────────────────────────────────────────────────────
def ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        val = input(f"{prompt}{suffix}: ").strip()
        if val:
            return val
        if default is not None:
            return default
        print("  (required)")


def ask_int(prompt: str, default: int | None = None) -> int:
    d = None if default is None else str(default)
    while True:
        try:
            return int(ask(prompt, d))
        except ValueError:
            print("  enter an integer")


def ask_choice(prompt: str, choices: tuple[str, ...], default: str) -> str:
    while True:
        val = ask(f"{prompt} {list(choices)}", default)
        if val in choices:
            return val
        print(f"  choose one of {choices}")


def ask_list(prompt: str, default: str = "") -> list[str]:
    raw = ask(f"{prompt} (comma-separated)", default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def ask_yn(prompt: str, default: bool = True) -> bool:
    d = "y" if default else "n"
    return ask(f"{prompt} (y/n)", d).lower().startswith("y")


# ── wizard ─────────────────────────────────────────────────────────────────────
def run_wizard() -> DatasetConfig:
    print("\n=== convert_your_data — setup wizard ===\n")

    fmt = ask_choice("1) Source format", SUPPORTED_FORMATS, "hdf5")

    # DROID and LIBERO already have dedicated pipelines in this repo — redirect.
    if fmt == "libero":
        raise SystemExit(
            "\nLIBERO has a dedicated pipeline — use it instead of this wizard:\n"
            "  cd examples/pipeline_libero  (edit pipeline_config.py, then: bash run_pipeline.sh)\n"
            "  underlying converter: examples/libero/convert_libero_data_to_lerobot.py\n"
        )
    if fmt == "droid":
        raise SystemExit(
            "\nDROID is trained directly from RLDS — no LeRobot conversion needed:\n"
            "  RLDS loader: src/openpi/training/droid_rlds_dataset.py\n"
            "  example:     examples/droid/\n"
            "  Set rlds_data_dir in your TrainConfig (see DROID configs in src/openpi/training/config.py).\n"
        )

    data_root = ask("2) Path to your raw data root")
    episode_glob = ask("   How to find episodes inside a task dir",
                       "data/episode*.hdf5" if fmt in ("hdf5", "custom", "libero") else "*")

    print("\n3) STATE / ACTION")
    state_keys = ask_list("   state source key(s) to concat (e.g. /joint_action/vector)")
    state_dim = ask_int("   state_dim (total width after concat)")
    convention = ask_choice("   action convention", ACTION_CONVENTIONS, "next_frame")
    if convention == "same_frame":
        action_keys = ask_list("   action source key(s)")
        action_dim = ask_int("   action_dim", state_dim)
    else:
        action_keys = []
        action_dim = state_dim
        print("   (next_frame → action is derived as state[t+1]; no action keys needed)")

    print("\n4) IMAGES")
    n_cams = ask_int("   number of cameras", 3)
    cameras: list[CameraSpec] = []
    for i in range(n_cams):
        print(f"   camera {i + 1}:")
        src = ask("     source key (e.g. /observation/head_camera/rgb)")
        name = ask("     LeRobot camera name", ["cam_high", "cam_left_wrist", "cam_right_wrist"][i]
                   if i < 3 else f"cam_{i}")
        encoded = ask_yn("     stored as JPEG/PNG bytes? (n = raw uint8 array)", True)
        cameras.append(CameraSpec(source_key=src, lerobot_name=name, encoded=encoded))

    print("\n5) INSTRUCTIONS")
    instr_mode = ask_choice("   instruction mode", INSTRUCTION_MODES, "per_episode_json")
    instr_path = instr_key = instr_field = instr_fixed = None
    if instr_mode == "per_episode_json":
        instr_path = ask("   instruction json filename (relative to task dir)", "instruction.json")
        instr_key = ask("   key template (use {idx} for episode index)", "episode_{idx}")
    elif instr_mode == "fixed":
        instr_fixed = ask("   fixed instruction string for all episodes")
    elif instr_mode == "field":
        instr_field = ask("   data key holding the instruction")
    # task_name → nothing extra

    print("\n6) TASKS")
    raw_tasks = ask_list("   raw task folder name(s)")
    repo_suffix = ask("   repo_id suffix appended to each task", "_lerobot")
    tasks = [[t, f"{t}{repo_suffix}"] for t in raw_tasks]
    output_mode = ask_choice("   combine into one dataset, or keep individual?",
                             OUTPUT_MODES, "combined")
    merged_repo_id = ask("   merged dataset repo_id", "all_tasks_lerobot") \
        if output_mode == "combined" else (tasks[0][1] if tasks else "my_dataset")

    print("\n7) DATASET SETTINGS")
    fps = ask_int("   fps", 25)
    robot_type = ask("   robot_type label", "unknown")
    cap = ask("   episodes per task cap (blank = all)", "")
    episodes_per_task = int(cap) if cap else None
    val_per_task = ask_int("   val episodes per task (last N)", 0)
    motors_in = ask_list("   motor names (blank = auto motor_0..N)", "")
    motor_names = motors_in or None
    norm_cfg = ask("   norm-stats config name (MUST equal your TrainConfig.name)", "my_train_config")

    cfg = DatasetConfig(
        source_format=fmt,
        data_root=data_root,
        episode_glob=episode_glob,
        state_keys=state_keys,
        action_keys=action_keys,
        state_dim=state_dim,
        action_dim=action_dim,
        action_convention=convention,
        cameras=cameras,
        image_shape=None,
        instruction_mode=instr_mode,
        instruction_path=instr_path,
        instruction_key_template=instr_key,
        instruction_field=instr_field,
        instruction_fixed=instr_fixed,
        tasks=tasks,
        output_mode=output_mode,
        merged_repo_id=merged_repo_id,
        fps=fps,
        robot_type=robot_type,
        motor_names=motor_names,
        episodes_per_task=episodes_per_task,
        val_per_task=val_per_task,
        norm_stats_config_name=norm_cfg,
    )
    cfg.validate()
    return cfg


def try_probe(cfg: DatasetConfig) -> None:
    """Best-effort: open the first episode and confirm keys/dims/cameras match."""
    try:
        from adapters import get_adapter
        adapter = get_adapter(cfg)
        raw, repo = cfg.tasks[0]
        eps = adapter.list_episodes(raw)
        ep = adapter.load_episode(raw, eps[0])
        print("\n── probe of first episode ──")
        print(f"  task '{raw}': {len(eps)} episode(s)")
        print(f"  state {ep.state.shape}  action {ep.action.shape}")
        for name, arr in ep.images.items():
            print(f"  image {name}: {arr.shape} dtype={arr.dtype}")
        print(f"  instruction: {ep.instruction!r}")
        if ep.state.shape[1] != cfg.state_dim:
            print(f"  [WARN] actual state dim {ep.state.shape[1]} != config state_dim {cfg.state_dim}")
    except NotImplementedError as e:
        print(f"\n[probe skipped] adapter not implemented: {e}")
    except Exception as e:  # noqa: BLE001
        print(f"\n[WARN] probe failed — double-check your keys/paths: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive setup wizard")
    parser.add_argument("--out", default="my_dataset_config.json")
    parser.add_argument("--no-probe", action="store_true", help="skip opening the first episode")
    args = parser.parse_args()

    cfg = run_wizard()
    if not args.no_probe:
        try_probe(cfg)

    cfg.save(args.out)
    print(f"\nWrote config → {args.out}")
    print("\nNext steps:")
    print(f"  python step1_convert_to_lerobot.py --config {args.out}")
    if cfg.output_mode == "combined":
        print(f"  python step3_merge_datasets.py     --config {args.out}")
    print(f"  python step2_compute_norm_stats.py --config {args.out}")
    print(f"  python step4_validate_dataset.py   --config {args.out}")
    print(f"\n  …or run all:  bash run_pipeline.sh {args.out}")


if __name__ == "__main__":
    main()
