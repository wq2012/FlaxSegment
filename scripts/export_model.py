#!/usr/bin/env python3
"""Export a trained FlaxSegment checkpoint to PyTorch safetensors and FP32/INT8 ONNX."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.export import export_to_onnx
from flaxsegment.models import build_flax_model
from flaxsegment.trainer import load_checkpoint_params


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a FlaxSegment checkpoint to safetensors + FP32/INT8 ONNX."
    )
    parser.add_argument(
        "--checkpoint-dir", required=True, help="Directory with flax_model.msgpack."
    )
    parser.add_argument("--output-dir", required=True, help="Destination export bundle directory.")
    parser.add_argument(
        "--checkpoint-file",
        default="flax_model.msgpack",
        help="Checkpoint filename inside --checkpoint-dir.",
    )
    parser.add_argument(
        "--raw-params", action="store_true", help="Export raw params instead of EMA."
    )
    parser.add_argument("--no-int8", action="store_true", help="Skip dynamic INT8 ONNX export.")
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "jax2tf"],
        default="auto",
        help="ONNX export backend.",
    )
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    cfg_path = (
        ckpt_dir / "config.yml"
        if (ckpt_dir / "config.yml").exists()
        else ckpt_dir / "config.json"
    )
    cfg = (
        FlaxSegmentConfig.load_yaml(cfg_path)
        if cfg_path.suffix == ".yml"
        else FlaxSegmentConfig.load_json(cfg_path)
    )

    model = build_flax_model(cfg)
    template = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 16000), dtype=jnp.float32),
        deterministic=True,
    )["params"]

    params, step = load_checkpoint_params(
        ckpt_dir / args.checkpoint_file,
        template,
        use_ema=not args.raw_params,
    )
    print(f"Loaded checkpoint from step {step} ({cfg.model.architecture})")
    report = export_to_onnx(
        cfg,
        params,
        args.output_dir,
        export_int8=not args.no_int8,
        backend=args.backend,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
