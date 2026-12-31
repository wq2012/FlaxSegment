"""Architecture 5: ERes2Net Multi-Scale Acoustic Stem + 4-layer Conformer (~6.5M params).

Inspired by `FlaxSpeaker`'s `ERes2Conformer`, adapted for 50 Hz frame-level speaker
segmentation by preserving temporal resolution after Stage 1 while extracting
multi-scale 2D harmonic/formant speaker representations with frame-level SE attention
and Multi-stage Feature Aggregation (MFA).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax.numpy as jnp

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models.layers import (
    ConformerBlock,
    DifferentiableLogMelFbank,
    PowersetSCDHead,
    SERes2Block2D,
)


class ERes2ConformerSegmenter(nn.Module):
    """ERes2Net-style multi-scale 2D stem + MFA + 4-layer Conformer segmentation head."""

    cfg: FlaxSegmentConfig

    @nn.compact
    def __call__(
        self,
        waveform: jnp.ndarray,
        cache: Optional[Dict[str, Any]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[Dict[str, jnp.ndarray], Optional[Dict[str, Any]]]:
        del cache
        acfg = self.cfg.audio
        mcfg = self.cfg.model

        fbank, _ = DifferentiableLogMelFbank(
            sample_rate=acfg.sample_rate,
            n_fft=acfg.n_fft,
            win_length=acfg.win_length,
            hop_length=acfg.hop_length,
            n_mels=acfg.n_mels,
            fmin=acfg.fmin,
            fmax=acfg.fmax,
            eps=acfg.eps,
            causal=False,
            name="fbank",
        )(waveform)

        bsz = waveform.shape[0]
        channels = list(mcfg.eres2_channels)  # default [32, 64, 96]
        num_blocks = list(mcfg.eres2_num_blocks)  # default [2, 2, 2]
        # Stage strides: S0 (1, 2) -> 100Hzx40, S1 (2, 2) -> 50Hzx20, S2 (1, 2) -> 50Hzx10
        stage_strides = [(1, 2), (2, 2), (1, 2)]

        h = fbank[..., None]  # (B, 2M, 80, 1)
        h = nn.Conv(
            features=channels[0],
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            use_bias=False,
            name="stem_conv",
        )(h)
        h = nn.LayerNorm(epsilon=1e-5, name="stem_ln")(h)
        h = nn.silu(h)

        stage_outs = []
        for s_idx, (ch, n_blk, st) in enumerate(zip(channels, num_blocks, stage_strides)):
            for b_idx in range(n_blk):
                stride = st if b_idx == 0 else (1, 1)
                h = SERes2Block2D(
                    channels=ch,
                    stride=stride,
                    scale=mcfg.eres2_scale,
                    se_reduction=mcfg.eres2_se_reduction,
                    name=f"stage{s_idx}_block{b_idx}",
                )(h)
            stage_outs.append(h)

        # Multi-stage Feature Aggregation (Stage 1 aligned in freq + Stage 2, both at 50 Hz)
        s1_aligned = nn.Conv(
            features=channels[1],
            kernel_size=(3, 3),
            strides=(1, 2),
            padding=((1, 1), (1, 1)),
            use_bias=False,
            name="mfa_s1_align",
        )(stage_outs[1])
        s1_aligned = nn.LayerNorm(epsilon=1e-5, name="mfa_s1_ln")(s1_aligned)
        s1_aligned = nn.silu(s1_aligned)

        fused = jnp.concatenate([s1_aligned, stage_outs[2]], axis=-1)  # (B, M, 10, C1+C2)
        t_out = fused.shape[1]
        h_seq = fused.reshape(bsz, t_out, -1)
        h_seq = nn.Dense(mcfg.d_model, name="mfa_proj")(h_seq)
        h_seq = nn.LayerNorm(epsilon=1e-5, name="mfa_ln")(h_seq)
        h_seq = nn.Dropout(rate=mcfg.dropout)(h_seq, deterministic=deterministic)

        for idx in range(mcfg.num_layers):
            h_seq, _ = ConformerBlock(
                d_model=mcfg.d_model,
                num_heads=mcfg.num_heads,
                conv_kernel_size=mcfg.conv_kernel_size,
                ffn_expansion=mcfg.ffn_expansion,
                causal=False,
                dropout=mcfg.dropout,
                name=f"conformer_{idx}",
            )(h_seq, deterministic=deterministic)

        outputs = PowersetSCDHead(
            hidden_dim=mcfg.head_hidden_dim,
            num_powerset_classes=mcfg.num_powerset_classes,
            name="head",
        )(h_seq)
        return outputs, None
