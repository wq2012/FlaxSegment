"""Architectures 2, 3, 4: Log-Mel Fbank + 2x Conv2d Subsampling + Conformer Segmenter.

Covers:
  - `fbank_conformer_small` (~3.5M params, non-causal)
  - `fbank_conformer_base` (~9.5M params, non-causal flagship)
  - `fbank_conformer_causal` (~4.0M params, exact causal streaming!)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax.numpy as jnp

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models.layers import (
    ConformerBlock,
    Conv2dSubsampling2x,
    DifferentiableLogMelFbank,
    PowersetSCDHead,
)


class FbankConformerSegmenter(nn.Module):
    """Differentiable 80-Mel Fbank + 2x Conv2d subsampling + Conformer stack."""

    cfg: FlaxSegmentConfig

    @nn.compact
    def __call__(
        self,
        waveform: jnp.ndarray,
        cache: Optional[Dict[str, Any]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[Dict[str, jnp.ndarray], Optional[Dict[str, Any]]]:
        acfg = self.cfg.audio
        mcfg = self.cfg.model

        wav_cache = None if cache is None else cache.get("wav")
        sub_cache = None if cache is None else cache.get("sub")
        blk_caches = None if cache is None else cache.get("blocks")

        fbank, next_wav_cache = DifferentiableLogMelFbank(
            sample_rate=acfg.sample_rate,
            n_fft=acfg.n_fft,
            win_length=acfg.win_length,
            hop_length=acfg.hop_length,
            n_mels=acfg.n_mels,
            fmin=acfg.fmin,
            fmax=acfg.fmax,
            eps=acfg.eps,
            causal=mcfg.causal,
            name="fbank",
        )(waveform, wav_cache=wav_cache)

        h, next_sub_cache = Conv2dSubsampling2x(
            d_model=mcfg.d_model,
            channels=mcfg.subsampling_channels,
            n_mels=acfg.n_mels,
            causal=mcfg.causal,
            dropout=mcfg.dropout,
            name="subsampling",
        )(fbank, cache=sub_cache, deterministic=deterministic)

        next_blocks: Dict[str, Any] = {}
        for idx in range(mcfg.num_layers):
            b_cache = None if blk_caches is None else blk_caches.get(f"block_{idx}")
            h, next_b = ConformerBlock(
                d_model=mcfg.d_model,
                num_heads=mcfg.num_heads,
                conv_kernel_size=mcfg.conv_kernel_size,
                ffn_expansion=mcfg.ffn_expansion,
                causal=mcfg.causal,
                max_cache_frames=mcfg.max_cache_frames,
                dropout=mcfg.dropout,
                name=f"conformer_{idx}",
            )(h, cache=b_cache, deterministic=deterministic)
            if mcfg.causal:
                next_blocks[f"block_{idx}"] = next_b

        outputs = PowersetSCDHead(
            hidden_dim=mcfg.head_hidden_dim,
            num_powerset_classes=mcfg.num_powerset_classes,
            name="head",
        )(h)

        next_cache = (
            {"wav": next_wav_cache, "sub": next_sub_cache, "blocks": next_blocks}
            if mcfg.causal
            else None
        )
        return outputs, next_cache


def init_conformer_streaming_cache(
    cfg: FlaxSegmentConfig,
    batch_size: int = 1,
) -> Optional[Dict[str, Any]]:
    """Allocate deterministic zero-initialized streaming cache for `fbank_conformer_causal`."""
    mcfg = cfg.model
    acfg = cfg.audio
    if not mcfg.causal:
        return None

    head_dim = mcfg.d_model // mcfg.num_heads
    pad_wav = acfg.win_length - acfg.hop_length  # 240
    f_mid = acfg.n_mels // 2  # 40
    blocks: Dict[str, Any] = {}
    for idx in range(mcfg.num_layers):
        blocks[f"block_{idx}"] = {
            "attn": {
                "k": jnp.zeros(
                    (batch_size, mcfg.max_cache_frames, mcfg.num_heads, head_dim),
                    dtype=jnp.float32,
                ),
                "v": jnp.zeros(
                    (batch_size, mcfg.max_cache_frames, mcfg.num_heads, head_dim),
                    dtype=jnp.float32,
                ),
                "valid_len": jnp.zeros((batch_size,), dtype=jnp.int32),
            },
            "conv": jnp.zeros(
                (batch_size, mcfg.conv_kernel_size - 1, mcfg.d_model),
                dtype=jnp.float32,
            ),
        }

    return {
        "wav": jnp.zeros((batch_size, pad_wav), dtype=jnp.float32),
        "sub": {
            "conv1": jnp.zeros((batch_size, 1, acfg.n_mels, 1), dtype=jnp.float32),
            "conv2": jnp.zeros(
                (batch_size, 2, f_mid, mcfg.subsampling_channels), dtype=jnp.float32
            ),
        },
        "blocks": blocks,
    }
