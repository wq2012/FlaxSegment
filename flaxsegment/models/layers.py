"""Reusable JAX/Flax building blocks for FlaxSegment architectures.

Every layer uses explicit `epsilon=1e-5` LayerNorm, safe L2 norms
(`sqrt(sum(x^2) + 1e-12)`), and explicit static padding so that:
  1. JAX Flax, standalone PyTorch, and ONNX Runtime FP32 achieve `< 1e-4`
     numerical parity on dynamic-length inputs.
  2. Causal modules maintain explicit functional state caches for exact
     offline vs. chunk-by-chunk streaming equivalence.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from flaxsegment.audio import (
    build_dft_conv_kernels,
    build_mel_filterbank,
)


def alibi_slopes(num_heads: int) -> jnp.ndarray:
    """Standard geometric ALiBi head slopes (Press et al., 2022)."""
    closest_pow2 = 2 ** math.floor(math.log2(max(num_heads, 1)))
    base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < num_heads:
        extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
        extra = [extra_base ** (2 * i + 1) for i in range(num_heads - closest_pow2)]
        slopes.extend(extra)
    return jnp.asarray(slopes[:num_heads], dtype=jnp.float32)


class DifferentiableLogMelFbank(nn.Module):
    """Differentiable 80-dim log-Mel Fbank implemented with fixed Conv1D DFT kernels.

    Avoids complex FFT ops so `jax2tf` / `tf2onnx` / `torch.onnx.export` export
    cleanly to opset-17 ONNX and match pure-NumPy & PyTorch to `< 1e-5`.
    """

    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    fmin: float = 20.0
    fmax: float = 7600.0
    eps: float = 1e-6
    causal: bool = False

    @nn.compact
    def __call__(
        self,
        waveform: jnp.ndarray,
        wav_cache: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """Compute `(B, T_100hz, n_mels)` log-Mel Fbank from `(B, T_wav)` audio."""
        bsz = waveform.shape[0]
        pad_total = self.win_length - self.hop_length  # 240
        next_cache: Optional[jnp.ndarray] = None

        if self.causal:
            if wav_cache is None:
                cache = jnp.zeros((bsz, pad_total), dtype=waveform.dtype)
            else:
                cache = wav_cache
            padded = jnp.concatenate([cache, waveform], axis=1)
            next_cache = padded[:, -pad_total:] if pad_total > 0 else cache
        else:
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            padded = jnp.pad(waveform, ((0, 0), (pad_left, pad_right)))

        dft_np = build_dft_conv_kernels(n_fft=self.n_fft, win_length=self.win_length)
        mel_np = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            norm="slaney",
        )
        dft_k = jnp.asarray(dft_np, dtype=waveform.dtype)  # (W, 1, 2F)
        mel_fb = jnp.asarray(mel_np, dtype=waveform.dtype)  # (F, n_mels)

        # Conv1D over (B, T_pad, 1) with kernel (W, 1, 2F)
        spec_ri = jax.lax.conv_general_dilated(
            lhs=padded[:, :, None],
            rhs=dft_k,
            window_strides=(self.hop_length,),
            padding="VALID",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        n_freqs = self.n_fft // 2 + 1
        real = spec_ri[..., :n_freqs]
        imag = spec_ri[..., n_freqs:]
        power = jnp.square(real) + jnp.square(imag)
        mel = jnp.matmul(power, mel_fb)
        log_mel = jnp.log(mel + self.eps)
        return log_mel, next_cache


class WhisperLogMelFbank(nn.Module):
    """Differentiable Whisper-exact 80-dim log-Mel frontend `(B, T_wav // 160, 80)`."""

    sample_rate: int = 16000
    n_fft: int = 400
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80

    @nn.compact
    def __call__(self, waveform: jnp.ndarray) -> jnp.ndarray:
        pad = self.n_fft // 2  # 200
        # Explicit slice-reverse reflect padding works cleanly for dynamic T >= 320 in ONNX.
        left = waveform[:, pad:0:-1]
        right = waveform[:, -2 : -(pad + 2) : -1]
        padded = jnp.concatenate([left, waveform, right], axis=1)

        dft_k = jnp.asarray(
            build_dft_conv_kernels(n_fft=self.n_fft, win_length=self.win_length),
            dtype=waveform.dtype,
        )
        mel_fb = jnp.asarray(
            build_mel_filterbank(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                fmin=0.0,
                fmax=float(self.sample_rate) / 2.0,
                norm="slaney",
            ),
            dtype=waveform.dtype,
        )
        spec_ri = jax.lax.conv_general_dilated(
            lhs=padded[:, :, None],
            rhs=dft_k,
            window_strides=(self.hop_length,),
            padding="VALID",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        # Drop trailing frame to match Whisper (160,000 samples -> 1,000 frames).
        spec_ri = spec_ri[:, :-1, :]
        n_freqs = self.n_fft // 2 + 1
        power = jnp.square(spec_ri[..., :n_freqs]) + jnp.square(spec_ri[..., n_freqs:])
        mel = jnp.matmul(power, mel_fb)
        log_spec = jnp.log(jnp.maximum(mel, 1e-10)) / math.log(10.0)
        max_val = jnp.max(log_spec, axis=(1, 2), keepdims=True)
        log_spec = jnp.maximum(log_spec, max_val - 8.0)
        return (log_spec + 4.0) / 4.0


def _mel_spaced_sinc_init(
    out_channels: int,
    sample_rate: int = 16000,
    min_low_hz: float = 50.0,
    min_band_hz: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize SincConv1d filterbank cutoff frequencies on a Mel scale."""
    high_hz = float(sample_rate) / 2.0 - (min_low_hz + min_band_hz)
    low_mel = 2595.0 * np.log10(1.0 + min_low_hz / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + high_hz / 700.0)
    mels = np.linspace(low_mel, high_mel, out_channels + 1, dtype=np.float64)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    low_hz = hz[:-1].astype(np.float32)
    band_hz = np.diff(hz).astype(np.float32)
    return low_hz, band_hz


class SincConv1d(nn.Module):
    """Clean-room parametric SincNet bandpass convolution layer (Ravanelli & Bengio, 2018)."""

    out_channels: int = 80
    kernel_size: int = 251
    stride: int = 10
    sample_rate: int = 16000
    min_low_hz: float = 50.0
    min_band_hz: float = 50.0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply parametric sinc bandpass filters to `(B, T, 1)` -> `(B, T', out_channels)`."""
        if self.kernel_size % 2 == 0:
            raise ValueError("SincConv1d requires an odd kernel_size.")

        init_low, init_band = _mel_spaced_sinc_init(
            self.out_channels,
            sample_rate=self.sample_rate,
            min_low_hz=self.min_low_hz,
            min_band_hz=self.min_band_hz,
        )
        low_hz = self.param(
            "low_hz", lambda _rng, _shape: jnp.asarray(init_low), (self.out_channels,)
        )
        band_hz = self.param(
            "band_hz", lambda _rng, _shape: jnp.asarray(init_band), (self.out_channels,)
        )

        low = self.min_low_hz + jnp.abs(low_hz)
        high = jnp.clip(
            low + self.min_band_hz + jnp.abs(band_hz),
            self.min_low_hz + self.min_band_hz,
            float(self.sample_rate) / 2.0,
        )
        band = jnp.maximum(high - low, 1.0)  # (C,)

        half = (self.kernel_size - 1) // 2
        n_lin = np.linspace(0, half - 1, half, dtype=np.float64)
        window_half = (
            0.54 - 0.46 * np.cos(2.0 * np.pi * n_lin / float(self.kernel_size - 1))
        ).astype(np.float32)
        t_right = (
            np.arange(-half, 0, dtype=np.float64) / float(self.sample_rate)
        ).astype(np.float32)  # negative times, shape (half,)

        t_r = jnp.asarray(t_right)[None, :]  # (1, half)
        win_h = jnp.asarray(window_half)[None, :]  # (1, half)

        f_low = 2.0 * math.pi * low[:, None] * t_r
        f_high = 2.0 * math.pi * high[:, None] * t_r
        # Normalized so center tap equals 1.0 without any 0/0 division.
        denom = 2.0 * math.pi * band[:, None] * t_r
        bp_left = ((jnp.sin(f_high) - jnp.sin(f_low)) / denom) * win_h
        bp_center = jnp.ones((self.out_channels, 1), dtype=x.dtype)
        bp_right = bp_left[:, ::-1]
        filters = jnp.concatenate([bp_left, bp_center, bp_right], axis=1)  # (C, K)
        # Scale by 2 * band / sr for energy consistency across filter bandwidths
        filters = filters * (2.0 * band[:, None] / float(self.sample_rate))
        # Reshape to (K, 1, C) for NWC/WIO conv
        kernel = jnp.transpose(filters, (1, 0))[:, None, :]

        pad = half
        return jax.lax.conv_general_dilated(
            lhs=x,
            rhs=kernel,
            window_strides=(self.stride,),
            padding=((pad, pad),),
            dimension_numbers=("NWC", "WIO", "NWC"),
        )


class Conv2dSubsampling2x(nn.Module):
    """2x temporal and 4x frequency Conv2D subsampling (100 Hz -> 50 Hz).

    Supports both non-causal symmetric padding and exact streaming causal padding:
      - Conv1 (k=3x3, s=2x2): causal pad_t=(1, 0) (cache=1 frame at 100 Hz)
      - Conv2 (k=3x3, s=1x2): causal pad_t=(2, 0) (cache=2 frames at 50 Hz)
    """

    d_model: int
    channels: int = 32
    n_mels: int = 80
    causal: bool = False
    dropout: float = 0.1

    @nn.compact
    def __call__(
        self,
        fbank: jnp.ndarray,
        cache: Optional[Dict[str, jnp.ndarray]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, jnp.ndarray]]]:
        bsz = fbank.shape[0]
        h = fbank[..., None]  # (B, T_100, 80, 1)

        if self.causal:
            c1_prev = (
                jnp.zeros((bsz, 1, self.n_mels, 1), dtype=h.dtype)
                if cache is None
                else cache["conv1"]
            )
            h1_in = jnp.concatenate([c1_prev, h], axis=1)
            next_c1 = h1_in[:, -1:, :, :]
            h = nn.Conv(
                features=self.channels,
                kernel_size=(3, 3),
                strides=(2, 2),
                padding=((0, 0), (1, 1)),
                name="conv1",
            )(h1_in)
        else:
            next_c1 = None
            h = nn.Conv(
                features=self.channels,
                kernel_size=(3, 3),
                strides=(2, 2),
                padding=((1, 1), (1, 1)),
                name="conv1",
            )(h)
        h = nn.LayerNorm(epsilon=1e-5, name="ln1")(h)
        h = nn.silu(h)

        f_mid = h.shape[2]  # 40
        if self.causal:
            c2_prev = (
                jnp.zeros((bsz, 2, f_mid, self.channels), dtype=h.dtype)
                if cache is None
                else cache["conv2"]
            )
            h2_in = jnp.concatenate([c2_prev, h], axis=1)
            next_c2 = h2_in[:, -2:, :, :]
            h = nn.Conv(
                features=self.channels,
                kernel_size=(3, 3),
                strides=(1, 2),
                padding=((0, 0), (1, 1)),
                name="conv2",
            )(h2_in)
        else:
            next_c2 = None
            h = nn.Conv(
                features=self.channels,
                kernel_size=(3, 3),
                strides=(1, 2),
                padding=((1, 1), (1, 1)),
                name="conv2",
            )(h)
        h = nn.LayerNorm(epsilon=1e-5, name="ln2")(h)
        h = nn.silu(h)

        # (B, T_50, 20, C) -> (B, T_50, 20 * C) -> (B, T_50, d_model)
        t_out = h.shape[1]
        h = h.reshape(bsz, t_out, -1)
        h = nn.Dense(self.d_model, name="out_proj")(h)
        h = nn.LayerNorm(epsilon=1e-5, name="out_ln")(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)

        next_cache = {"conv1": next_c1, "conv2": next_c2} if self.causal else None
        return h, next_cache


class DepthwiseConvModule(nn.Module):
    """Conformer depthwise conv module supporting exact causal streaming & non-causal."""

    d_model: int
    kernel_size: int = 15
    causal: bool = False
    dropout: float = 0.1

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[jnp.ndarray] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        bsz, _, dim = x.shape
        h = nn.LayerNorm(epsilon=1e-5, name="pre_ln")(x)
        h = nn.Dense(2 * dim, name="pw1")(h)
        h_a, h_b = jnp.split(h, 2, axis=-1)
        h = h_a * jax.nn.sigmoid(h_b)

        pad_len = self.kernel_size - 1
        if self.causal:
            if cache is None:
                cache = jnp.zeros((bsz, pad_len, dim), dtype=h.dtype)
            h_cat = jnp.concatenate([cache, h], axis=1)
            next_cache = h_cat[:, -pad_len:, :] if pad_len > 0 else cache
            h_conv = nn.Conv(
                features=dim,
                kernel_size=(self.kernel_size,),
                feature_group_count=dim,
                padding="VALID",
                name="dw_conv",
            )(h_cat)
        else:
            next_cache = None
            pad_l = pad_len // 2
            pad_r = pad_len - pad_l
            h_conv = nn.Conv(
                features=dim,
                kernel_size=(self.kernel_size,),
                feature_group_count=dim,
                padding=((pad_l, pad_r),),
                name="dw_conv",
            )(h)

        h_conv = nn.LayerNorm(epsilon=1e-5, name="post_ln")(h_conv)
        h_conv = nn.silu(h_conv)
        h_conv = nn.Dense(dim, name="pw2")(h_conv)
        h_conv = nn.Dropout(rate=self.dropout)(h_conv, deterministic=deterministic)
        return h_conv, next_cache


class StreamingMultiHeadAttention(nn.Module):
    """Multi-head self-attention with ALiBi (causal sliding-window or full bidirectional)."""

    d_model: int
    num_heads: int = 4
    causal: bool = False
    max_cache_frames: int = 100
    dropout: float = 0.1

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[Dict[str, jnp.ndarray]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, jnp.ndarray]]]:
        bsz, t_len, dim = x.shape
        head_dim = dim // self.num_heads
        if head_dim * self.num_heads != dim:
            raise ValueError(
                f"d_model={dim} must be divisible by num_heads={self.num_heads}"
            )

        h = nn.LayerNorm(epsilon=1e-5, name="ln")(x)
        q = nn.Dense(dim, use_bias=False, name="q_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        k = nn.Dense(dim, use_bias=False, name="k_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        v = nn.Dense(dim, use_bias=False, name="v_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )

        scale = 1.0 / math.sqrt(float(head_dim))
        slopes = alibi_slopes(self.num_heads)

        if self.causal:
            w = int(self.max_cache_frames)
            if cache is None:
                k_cache = jnp.zeros((bsz, w, self.num_heads, head_dim), dtype=k.dtype)
                v_cache = jnp.zeros((bsz, w, self.num_heads, head_dim), dtype=v.dtype)
                valid_len = jnp.zeros((bsz,), dtype=jnp.int32)
            else:
                k_cache = cache["k"]
                v_cache = cache["v"]
                valid_len = cache["valid_len"]

            k_all = jnp.concatenate([k_cache, k], axis=1)  # (B, W + T, H, d)
            v_all = jnp.concatenate([v_cache, v], axis=1)  # (B, W + T, H, d)
            total_k = w + t_len

            q_pos = jnp.arange(t_len, dtype=jnp.int32)[:, None] + w
            k_pos = jnp.arange(total_k, dtype=jnp.int32)[None, :]
            rel_dist = q_pos - k_pos  # (T, W + T)

            window_ok = (rel_dist >= 0) & (rel_dist <= w)
            min_valid_k = (w - valid_len)[:, None, None]
            valid_ok = k_pos[None, :, :] >= min_valid_k
            mask = window_ok[None, :, :] & valid_ok  # (B, T, W + T)

            alibi = -slopes[None, :, None, None] * jnp.maximum(rel_dist, 0).astype(
                jnp.float32
            )[None, None, :, :]

            logits = jnp.einsum("bthd,bshd->bhts", q, k_all) * scale + alibi
            logits = jnp.where(mask[:, None, :, :], logits, -1e9)
            probs = jax.nn.softmax(logits, axis=-1)
            probs = nn.Dropout(rate=self.dropout)(probs, deterministic=deterministic)

            ctx = jnp.einsum("bhts,bshd->bthd", probs, v_all)
            next_cache: Optional[Dict[str, jnp.ndarray]] = {
                "k": k_all[:, -w:, :, :],
                "v": v_all[:, -w:, :, :],
                "valid_len": jnp.minimum(valid_len + t_len, w),
            }
        else:
            q_pos = jnp.arange(t_len, dtype=jnp.int32)[:, None]
            k_pos = jnp.arange(t_len, dtype=jnp.int32)[None, :]
            abs_dist = jnp.abs(q_pos - k_pos).astype(jnp.float32)
            alibi = -slopes[None, :, None, None] * abs_dist[None, None, :, :]
            logits = jnp.einsum("bthd,bshd->bhts", q, k) * scale + alibi
            probs = jax.nn.softmax(logits, axis=-1)
            probs = nn.Dropout(rate=self.dropout)(probs, deterministic=deterministic)
            ctx = jnp.einsum("bhts,bshd->bthd", probs, v)
            next_cache = None

        out = nn.Dense(dim, name="out_proj")(ctx.reshape(bsz, t_len, dim))
        out = nn.Dropout(rate=self.dropout)(out, deterministic=deterministic)
        return out, next_cache


class FeedForwardModule(nn.Module):
    """Macaron-style Conformer feed-forward block."""

    d_model: int
    expansion: int = 4
    dropout: float = 0.1

    @nn.compact
    def __call__(self, x: jnp.ndarray, *, deterministic: bool = True) -> jnp.ndarray:
        h = nn.LayerNorm(epsilon=1e-5, name="ln")(x)
        h = nn.Dense(self.d_model * self.expansion, name="fc1")(h)
        h = nn.silu(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        h = nn.Dense(self.d_model, name="fc2")(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        return h


class ConformerBlock(nn.Module):
    """Standard Macaron Conformer block with optional exact causal streaming cache."""

    d_model: int
    num_heads: int = 4
    conv_kernel_size: int = 15
    ffn_expansion: int = 4
    causal: bool = False
    max_cache_frames: int = 100
    dropout: float = 0.1

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        cache: Optional[Dict[str, Any]] = None,
        *,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, Any]]]:
        attn_cache = None if cache is None else cache.get("attn")
        conv_cache = None if cache is None else cache.get("conv")

        x = x + 0.5 * FeedForwardModule(
            self.d_model, self.ffn_expansion, self.dropout, name="ffn1"
        )(x, deterministic=deterministic)

        attn_out, next_attn = StreamingMultiHeadAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            causal=self.causal,
            max_cache_frames=self.max_cache_frames,
            dropout=self.dropout,
            name="mhsa",
        )(x, attn_cache, deterministic=deterministic)
        x = x + attn_out

        conv_out, next_conv = DepthwiseConvModule(
            d_model=self.d_model,
            kernel_size=self.conv_kernel_size,
            causal=self.causal,
            dropout=self.dropout,
            name="conv",
        )(x, conv_cache, deterministic=deterministic)
        x = x + conv_out

        x = x + 0.5 * FeedForwardModule(
            self.d_model, self.ffn_expansion, self.dropout, name="ffn2"
        )(x, deterministic=deterministic)

        next_cache = {"attn": next_attn, "conv": next_conv} if self.causal else None
        return x, next_cache


class SERes2Block2D(nn.Module):
    """ERes2Net-style multi-scale 2D Res2Net block with frame-level SE channel attention."""

    channels: int
    stride: Tuple[int, int] = (1, 1)
    scale: int = 4
    se_reduction: int = 4

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        in_ch = x.shape[-1]
        if self.channels % self.scale != 0:
            raise ValueError(
                f"channels={self.channels} must be divisible by scale={self.scale}"
            )
        width = self.channels // self.scale

        # Stride applied on conv1 so all multi-scale splits share the same spatial grid.
        h = nn.Conv(
            features=self.channels,
            kernel_size=(3, 3),
            strides=self.stride,
            padding=((1, 1), (1, 1)),
            use_bias=False,
            name="conv1",
        )(x)
        h = nn.LayerNorm(epsilon=1e-5, name="ln1")(h)
        h = nn.silu(h)

        splits = jnp.split(h, self.scale, axis=-1)
        ys = [splits[0]]
        for s_idx in range(1, self.scale):
            cur = splits[s_idx] if s_idx == 1 else (splits[s_idx] + ys[-1])
            cur = nn.Conv(
                features=width,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding=((1, 1), (1, 1)),
                use_bias=False,
                name=f"res2_conv_{s_idx}",
            )(cur)
            cur = nn.LayerNorm(epsilon=1e-5, name=f"res2_ln_{s_idx}")(cur)
            cur = nn.silu(cur)
            ys.append(cur)

        h = jnp.concatenate(ys, axis=-1)
        h = nn.Conv(
            features=self.channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="VALID",
            use_bias=False,
            name="conv3",
        )(h)
        h = nn.LayerNorm(epsilon=1e-5, name="ln3")(h)

        # Frame-level frequency-pooled Squeeze-and-Excitation preserves temporal sharpness
        se_hidden = max(self.channels // self.se_reduction, 8)
        se = jnp.mean(h, axis=2, keepdims=True)  # (B, T, 1, C)
        se = nn.Dense(se_hidden, name="se_fc1")(se)
        se = nn.silu(se)
        se = nn.Dense(self.channels, name="se_fc2")(se)
        h = h * jax.nn.sigmoid(se)

        if self.stride != (1, 1) or in_ch != self.channels:
            residual = nn.Conv(
                features=self.channels,
                kernel_size=(1, 1),
                strides=self.stride,
                padding="VALID",
                use_bias=False,
                name="shortcut_conv",
            )(x)
            residual = nn.LayerNorm(epsilon=1e-5, name="shortcut_ln")(residual)
        else:
            residual = x

        return nn.silu(h + residual)


class PowersetSCDHead(nn.Module):
    """Unified 7-class powerset log-prob head + lightweight auxiliary SCD logit head."""

    hidden_dim: int = 192
    num_powerset_classes: int = 7

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        h = nn.LayerNorm(epsilon=1e-5, name="final_ln")(x)
        h = nn.Dense(self.hidden_dim, name="head_fc")(h)
        h = nn.silu(h)
        powerset_logits = nn.Dense(self.num_powerset_classes, name="powerset_proj")(h)
        powerset_log_probs = jax.nn.log_softmax(powerset_logits, axis=-1)
        scd_logits = nn.Dense(1, name="scd_proj")(h)[..., 0]
        return {
            "powerset_log_probs": powerset_log_probs,
            "scd_logits": scd_logits,
        }
