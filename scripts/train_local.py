#!/usr/bin/env python3
"""Local CPU/GPU/TPU training script for FlaxSegment."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.trainer import (
    ShardedPowersetDataset,
    SyntheticPowersetDataset,
    run_training_loop,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a FlaxSegment model locally.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", required=True, help="Checkpoint & log output directory.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing train_shard_*.npz and dev_shard_*.npz. "
        "Omit to run synthetic smoke training.",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--steps-per-loop", type=int, default=None, help="Override jax.lax.scan micro-steps."
    )
    parser.add_argument(
        "--whisper-weights",
        default=None,
        help="Optional local path or HF repo ID for whisper_enc_powerset initialization.",
    )
    args = parser.parse_args()

    cfg = FlaxSegmentConfig.load_yaml(args.config)
    if args.steps is not None:
        cfg.train.total_steps = int(args.steps)
    if args.batch_size is not None:
        cfg.train.batch_size = int(args.batch_size)
    if args.steps_per_loop is not None:
        cfg.train.steps_per_loop = int(args.steps_per_loop)

    dev_batches = None
    if args.data_dir:
        data_dir = Path(args.data_dir)
        train_shards = sorted(glob.glob(str(data_dir / cfg.data.train_shard_glob)))
        dev_shards = sorted(glob.glob(str(data_dir / cfg.data.dev_shard_glob)))
        if not train_shards:
            raise FileNotFoundError(
                f"No training shards matching {cfg.data.train_shard_glob} in {data_dir}"
            )
        train_ds = ShardedPowersetDataset(
            train_shards,
            license_tier=cfg.data.license_tier,
            seed=cfg.train.seed,
            augment=True,
            augment_gain_db=cfg.data.augment_gain_db,
            augment_noise_prob=cfg.data.augment_noise_prob,
            augment_noise_std_max=cfg.data.augment_noise_std_max,
            augment_polarity_prob=cfg.data.augment_polarity_prob,
        )
        batch_fn = train_ds.sample_batch
        if dev_shards:
            dev_ds = ShardedPowersetDataset(
                dev_shards,
                license_tier=cfg.data.license_tier,
                seed=cfg.train.seed + 999,
                augment=False,
            )
            dev_batches = [dev_ds.sample_batch(min(8, len(dev_ds))) for _ in range(4)]
    else:
        synth_train = SyntheticPowersetDataset(chunk_duration_sec=2.0, seed=cfg.train.seed)
        synth_dev = SyntheticPowersetDataset(chunk_duration_sec=2.0, seed=cfg.train.seed + 999)
        batch_fn = synth_train.sample_batch
        dev_batches = [synth_dev.sample_batch(min(4, cfg.train.batch_size)) for _ in range(2)]

    whisper_path = args.whisper_weights
    if whisper_path is None and cfg.model.architecture == "whisper_enc_powerset" and args.data_dir:
        whisper_path = cfg.model.whisper_model_id

    result = run_training_loop(
        cfg,
        batch_fn,
        args.output_dir,
        num_steps=cfg.train.total_steps,
        steps_per_loop=cfg.train.steps_per_loop,
        dev_batches=dev_batches,
        whisper_weights_path=whisper_path,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
