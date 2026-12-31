"""Architecture 1: Clean-room 50 Hz SincNet + 4-layer BiLSTM + Powerset/SCD (~1.5M params)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax
import jax.numpy as jnp

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models.layers import SincConv1d


class SincNetBiLSTMSegmenter(nn.Module):
    """Clean-room SincNet (320-sample stride = 50 Hz) + 4-layer BiLSTM + 2-layer MLP."""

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
        mcfg = self.cfg.model
        acfg = self.cfg.audio

        # Normalize waveform safely per chunk (eps inside sqrt avoids NaN grad on silence)
        rms = jnp.sqrt(jnp.mean(jnp.square(waveform), axis=-1, keepdims=True) + 1e-8)
        x = (waveform / rms)[..., None]  # (B, T_wav, 1)

        # Stage 0: Parametric SincConv1d (stride 10) + abs + MaxPool(4) -> stride 40
        h = SincConv1d(
            out_channels=mcfg.sincnet_out_channels,
            kernel_size=mcfg.sincnet_kernel_size,
            stride=10,
            sample_rate=acfg.sample_rate,
            name="sinc_conv",
        )(x)
        h = jnp.abs(h)
        h = nn.max_pool(h, window_shape=(4,), strides=(4,), padding="VALID")
        h = nn.LayerNorm(epsilon=1e-5, name="sinc_ln0")(h)
        h = nn.leaky_relu(h, negative_slope=0.01)

        # Stage 1: Conv1d(k=5, s=1) + MaxPool(4) -> stride 160
        h = nn.Conv(
            features=mcfg.sincnet_hidden_channels,
            kernel_size=(5,),
            strides=(1,),
            padding=((2, 2),),
            name="sinc_conv1",
        )(h)
        h = nn.max_pool(h, window_shape=(4,), strides=(4,), padding="VALID")
        h = nn.LayerNorm(epsilon=1e-5, name="sinc_ln1")(h)
        h = nn.leaky_relu(h, negative_slope=0.01)

        # Stage 2: Conv1d(k=5, s=1) + MaxPool(2) -> exact stride 320 (50 Hz)
        h = nn.Conv(
            features=mcfg.sincnet_hidden_channels,
            kernel_size=(5,),
            strides=(1,),
            padding=((2, 2),),
            name="sinc_conv2",
        )(h)
        h = nn.max_pool(h, window_shape=(2,), strides=(2,), padding="VALID")
        h = nn.LayerNorm(epsilon=1e-5, name="sinc_ln2")(h)
        h = nn.leaky_relu(h, negative_slope=0.01)

        # 4-layer BiLSTM
        hidden = mcfg.bilstm_hidden_size
        for layer_idx in range(mcfg.bilstm_num_layers):
            fwd_cell = nn.OptimizedLSTMCell(features=hidden, name=f"fwd_cell_{layer_idx}")
            bwd_cell = nn.OptimizedLSTMCell(features=hidden, name=f"bwd_cell_{layer_idx}")
            fwd_out = nn.RNN(fwd_cell, name=f"fwd_rnn_{layer_idx}")(h)
            bwd_out = nn.RNN(
                bwd_cell, reverse=True, keep_order=True, name=f"bwd_rnn_{layer_idx}"
            )(h)
            h = jnp.concatenate([fwd_out, bwd_out], axis=-1)
            if layer_idx < mcfg.bilstm_num_layers - 1:
                h = nn.Dropout(rate=mcfg.dropout)(h, deterministic=deterministic)

        # 2-layer MLP + Powerset & SCD heads
        h = nn.Dense(mcfg.mlp_hidden_dim, name="mlp_fc1")(h)
        h = nn.leaky_relu(h, negative_slope=0.01)
        h = nn.Dense(mcfg.mlp_hidden_dim, name="mlp_fc2")(h)
        h = nn.leaky_relu(h, negative_slope=0.01)

        powerset_logits = nn.Dense(mcfg.num_powerset_classes, name="powerset_proj")(h)
        powerset_log_probs = jax.nn.log_softmax(powerset_logits, axis=-1)
        scd_logits = nn.Dense(1, name="scd_proj")(h)[..., 0]
        return {
            "powerset_log_probs": powerset_log_probs,
            "scd_logits": scd_logits,
        }, None
