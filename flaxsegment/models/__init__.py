"""JAX/Flax model registry and factory for all 6 FlaxSegment architectures."""

from __future__ import annotations

from typing import Any, Dict, Optional

from flax import linen as nn
import jax

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models.conformer import (
    FbankConformerSegmenter,
    init_conformer_streaming_cache,
)
from flaxsegment.models.eres2_conformer import ERes2ConformerSegmenter
from flaxsegment.models.sincnet_bilstm import SincNetBiLSTMSegmenter
from flaxsegment.models.whisper_powerset import (
    WhisperEncoderPowersetSegmenter,
    load_whisper_encoder_weights_into_flax,
)


def build_flax_model(cfg: FlaxSegmentConfig) -> nn.Module:
    """Instantiate the JAX/Flax segmentation module specified by `cfg.model.architecture`."""
    cfg.validate()
    arch = cfg.model.architecture
    if arch == "sincnet_bilstm":
        return SincNetBiLSTMSegmenter(cfg=cfg)
    if arch in ("fbank_conformer_small", "fbank_conformer_base", "fbank_conformer_causal"):
        return FbankConformerSegmenter(cfg=cfg)
    if arch == "eres2_conformer_seg":
        return ERes2ConformerSegmenter(cfg=cfg)
    if arch == "whisper_enc_powerset":
        return WhisperEncoderPowersetSegmenter(cfg=cfg)
    raise ValueError(f"Unknown architecture: {arch!r}")


def init_streaming_cache(
    cfg: FlaxSegmentConfig,
    batch_size: int = 1,
) -> Optional[Dict[str, Any]]:
    """Initialize streaming state cache if `cfg.model.causal` is True, else `None`."""
    if not cfg.model.causal:
        return None
    if cfg.model.architecture == "fbank_conformer_causal":
        return init_conformer_streaming_cache(cfg, batch_size=batch_size)
    return None


def count_parameters(params: Any) -> int:
    """Count total scalar parameters in a Flax parameter pytree."""
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


__all__ = [
    "SincNetBiLSTMSegmenter",
    "FbankConformerSegmenter",
    "ERes2ConformerSegmenter",
    "WhisperEncoderPowersetSegmenter",
    "build_flax_model",
    "init_streaming_cache",
    "count_parameters",
    "load_whisper_encoder_weights_into_flax",
]
