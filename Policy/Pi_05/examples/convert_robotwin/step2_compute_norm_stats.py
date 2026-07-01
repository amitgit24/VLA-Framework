"""Step 2 — Compute normalization statistics that MATCH the training pipeline.

Norm stats must be computed on the SAME representation the model trains on. pi05 uses
two action spaces (see robotwin_lanes.py):

    endpose lane → actions are converted to **delta-endpose** before normalizing
    joint lane   → actions stay **absolute joint angles** (no delta)

So the stats for ``actions`` must be computed AFTER the config's DeltaActions transform
for the endpose lane — NOT on the raw absolute ``action`` column in the parquet (the old
behavior, which mismatched the delta the endpose model actually sees).

Rather than re-implement the delta here, this step runs the chosen ``TrainConfig``'s own
data transforms (``repack`` + ``AlohaInputs`` + ``DeltaActions`` …) — exactly the pipeline
training and inference use — and accumulates stats over the result. Endpose therefore gets
delta stats and the joint lane gets absolute stats, automatically and consistently.

Writes:
    <PI05_ROOT>/assets/<config-name>/<repo_id>/norm_stats.json

which is exactly where the trainer reads them (``assets/<TrainConfig.name>/<asset_id>/``).
``--config-name`` MUST equal the TrainConfig you launch training with, and its ``repo_id``
(e.g. ``all_tasks_robotwin``) is the dataset the stats are computed over.

Usage:
  python step2_compute_norm_stats.py                              # uses NORM_STATS_CONFIG_NAME
  python step2_compute_norm_stats.py --config-name pi05_multi_task_full
  python step2_compute_norm_stats.py --max-frames 200000         # subsample large datasets
"""

import argparse
import sys

from config import ASSETS_DIR
from config import NORM_STATS_CONFIG_NAME
from config import PI05_ROOT
import numpy as np
import tqdm

# Make the in-repo openpi importable (same interpreter as training: Pi_05/.venv).
if str(PI05_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PI05_ROOT / "src"))

import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms


class _RemoveStrings(_transforms.DataTransformFn):
    """Drop string fields (e.g. prompt) — not needed for stats and not JAX-friendly."""

    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2: compute delta-aware norm stats via the TrainConfig transforms."
    )
    parser.add_argument(
        "--config-name",
        default=NORM_STATS_CONFIG_NAME,
        help="TrainConfig name whose transforms define the state/action representation "
        "and whose repo_id the stats are computed over (default from config.py).",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--max-frames", type=int, default=None, help="Optional cap on frames sampled (speeds up large datasets)."
    )
    args = parser.parse_args()

    config = _config.get_config(args.config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    repo_id = data_config.repo_id
    if repo_id is None:
        raise SystemExit(f"TrainConfig '{args.config_name}' has no repo_id.")

    print(
        f"Computing norm stats via TrainConfig '{args.config_name}' on repo '{repo_id}'.\n"
        "Actions use the config's representation (endpose -> delta, joint -> absolute), "
        "matching training/inference."
    )

    # Build the dataset with the SAME transforms training uses (repack + data transforms,
    # which include DeltaActions for the endpose lane). Stats are accumulated on the result.
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _RemoveStrings(),
        ],
    )

    if args.max_frames is not None and args.max_frames < len(dataset):
        num_batches = max(1, args.max_frames // args.batch_size)
        shuffle = True
    else:
        num_batches = max(1, len(dataset) // args.batch_size)
        shuffle = False

    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )

    keys = ["state", "actions"]
    stats = {key: _normalize.RunningStats() for key in keys}
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: s.get_statistics() for key, s in stats.items()}

    out_dir = ASSETS_DIR / args.config_name / repo_id
    _normalize.save(out_dir, norm_stats)
    print(f"\nSaved -> {out_dir / 'norm_stats.json'}")


if __name__ == "__main__":
    main()
