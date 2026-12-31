"""Standalone Pure-PyTorch mirrors of all 6 FlaxSegment architectures (zero JAX required).

Loads `config.json` (or `config.yml`) + `model.safetensors` converted from JAX/Flax
checkpoints and produces bit-consistent `< 1e-4` numerical parity across offline
dynamic-length execution and causal chunk-by-chunk streaming.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flaxsegment.audio import (
    build_dft_conv_kernels,
    build_mel_filterbank,
    load_audio_16k,
    pad_waveform_to_stride,
)
from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.powerset import (
    SegmentationResult,
    extract_osd,
    extract_scd,
    extract_vad,
    powerset_to_multilabel,
    segment_audio,
    to_pyannote_compatible_curves,
    to_rttm,
)


def _alibi_slopes_torch(num_heads: int, device: torch.device) -> torch.Tensor:
    closest_pow2 = 2 ** math.floor(math.log2(max(num_heads, 1)))
    base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3.0)))
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < num_heads:
        extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3.0)))
        extra = [extra_base ** (2 * i + 1) for i in range(num_heads - closest_pow2)]
        slopes.extend(extra)
    return torch.tensor(slopes[:num_heads], dtype=torch.float32, device=device)


class TorchLogMelFbank(nn.Module):
    """Exact PyTorch mirror of `DifferentiableLogMelFbank`."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        fmin: float = 20.0,
        fmax: float = 7600.0,
        eps: float = 1e-6,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        self.eps = eps
        self.causal = causal

        dft_np = build_dft_conv_kernels(n_fft=n_fft, win_length=win_length)  # (W, 1, 2F)
        dft_pt = np.transpose(dft_np, (2, 1, 0)).copy()  # (2F, 1, W)
        mel_np = build_mel_filterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
            norm="slaney",
        )
        self.register_buffer("dft_kernel", torch.from_numpy(dft_pt), persistent=False)
        self.register_buffer("mel_fb", torch.from_numpy(mel_np), persistent=False)

    def forward(
        self,
        waveform: torch.Tensor,
        wav_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz = waveform.shape[0]
        pad_total = self.win_length - self.hop_length
        next_cache: Optional[torch.Tensor] = None

        if self.causal:
            if wav_cache is None:
                cache = torch.zeros(
                    (bsz, pad_total), dtype=waveform.dtype, device=waveform.device
                )
            else:
                cache = wav_cache
            padded = torch.cat([cache, waveform], dim=1)
            next_cache = padded[:, -pad_total:] if pad_total > 0 else cache
        else:
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            padded = F.pad(waveform, (pad_left, pad_right))

        spec_ri = F.conv1d(
            padded.unsqueeze(1), self.dft_kernel, stride=self.hop_length
        ).transpose(1, 2)
        real = spec_ri[..., : self.n_freqs]
        imag = spec_ri[..., self.n_freqs :]
        power = real * real + imag * imag
        mel = torch.matmul(power, self.mel_fb)
        return torch.log(mel + self.eps), next_cache


class TorchWhisperLogMelFbank(nn.Module):
    """Exact PyTorch mirror of `WhisperLogMelFbank`."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1
        dft_np = build_dft_conv_kernels(n_fft=n_fft, win_length=win_length)
        dft_pt = np.transpose(dft_np, (2, 1, 0)).copy()
        mel_np = build_mel_filterbank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=0.0,
            fmax=float(sample_rate) / 2.0,
            norm="slaney",
        )
        self.register_buffer("dft_kernel", torch.from_numpy(dft_pt), persistent=False)
        self.register_buffer("mel_fb", torch.from_numpy(mel_np), persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        pad = self.n_fft // 2
        left = torch.flip(waveform[:, 1 : pad + 1], dims=[1])
        right = torch.flip(waveform[:, -(pad + 1) : -1], dims=[1])
        padded = torch.cat([left, waveform, right], dim=1)
        spec_ri = F.conv1d(
            padded.unsqueeze(1), self.dft_kernel, stride=self.hop_length
        ).transpose(1, 2)
        spec_ri = spec_ri[:, :-1, :]
        power = (
            spec_ri[..., : self.n_freqs].square()
            + spec_ri[..., self.n_freqs :].square()
        )
        mel = torch.matmul(power, self.mel_fb)
        log_spec = torch.log(torch.clamp(mel, min=1e-10)) / math.log(10.0)
        max_val = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, max_val - 8.0)
        return (log_spec + 4.0) / 4.0


class TorchSincConv1d(nn.Module):
    """Exact PyTorch mirror of `SincConv1d`."""

    def __init__(
        self,
        out_channels: int = 80,
        kernel_size: int = 251,
        stride: int = 10,
        sample_rate: int = 16000,
        min_low_hz: float = 50.0,
        min_band_hz: float = 50.0,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        self.low_hz = nn.Parameter(torch.zeros(out_channels))
        self.band_hz = nn.Parameter(torch.zeros(out_channels))

        half = (kernel_size - 1) // 2
        n_lin = np.linspace(0, half - 1, half, dtype=np.float64)
        window_half = (
            0.54 - 0.46 * np.cos(2.0 * np.pi * n_lin / float(kernel_size - 1))
        ).astype(np.float32)
        t_right = (
            np.arange(-half, 0, dtype=np.float64) / float(sample_rate)
        ).astype(np.float32)
        self.register_buffer("window_half", torch.from_numpy(window_half), persistent=False)
        self.register_buffer("t_right", torch.from_numpy(t_right), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.min_low_hz + torch.abs(self.low_hz)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz),
            min=self.min_low_hz + self.min_band_hz,
            max=float(self.sample_rate) / 2.0,
        )
        band = torch.clamp(high - low, min=1.0)
        t_r = self.t_right.unsqueeze(0)
        win_h = self.window_half.unsqueeze(0)

        f_low = 2.0 * math.pi * low.unsqueeze(1) * t_r
        f_high = 2.0 * math.pi * high.unsqueeze(1) * t_r
        bp_left = (
            (torch.sin(f_high) - torch.sin(f_low))
            / (2.0 * math.pi * band.unsqueeze(1) * t_r)
        ) * win_h
        bp_center = torch.ones((self.out_channels, 1), dtype=x.dtype, device=x.device)
        bp_right = torch.flip(bp_left, dims=[1])
        filters = torch.cat([bp_left, bp_center, bp_right], dim=1)
        filters = filters * (2.0 * band.unsqueeze(1) / float(self.sample_rate))
        kernel = filters.unsqueeze(1)  # (C, 1, K)

        pad = (self.kernel_size - 1) // 2
        return F.conv1d(x, kernel, stride=self.stride, padding=pad)


class TorchConv2dSubsampling2x(nn.Module):
    """Exact PyTorch mirror of `Conv2dSubsampling2x`."""

    def __init__(
        self,
        d_model: int,
        channels: int = 32,
        n_mels: int = 80,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.n_mels = n_mels
        self.causal = causal
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(3, 3), stride=(2, 2), padding=0)
        self.ln1 = nn.LayerNorm(channels, eps=1e-5)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(3, 3), stride=(1, 2), padding=0)
        self.ln2 = nn.LayerNorm(channels, eps=1e-5)
        f_out = (n_mels // 4) * channels
        self.out_proj = nn.Linear(f_out, d_model)
        self.out_ln = nn.LayerNorm(d_model, eps=1e-5)

    def forward(
        self,
        fbank: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        # fbank: (B, T_100, 80) -> NCHW (B, 1, T_100, 80)
        bsz = fbank.shape[0]
        h = fbank.unsqueeze(1)

        if self.causal:
            c1_prev = (
                torch.zeros((bsz, 1, 1, self.n_mels), dtype=h.dtype, device=h.device)
                if cache is None
                else cache["conv1"]
            )
            h1_in = torch.cat([c1_prev, h], dim=2)
            next_c1 = h1_in[:, :, -1:, :]
            h = self.conv1(F.pad(h1_in, (1, 1, 0, 0)))
        else:
            next_c1 = None
            h = self.conv1(F.pad(h, (1, 1, 1, 1)))
        # Apply LayerNorm over channel dim C (NHWC convention)
        h = F.silu(self.ln1(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)

        f_mid = h.shape[3]
        if self.causal:
            c2_prev = (
                torch.zeros(
                    (bsz, self.channels, 2, f_mid), dtype=h.dtype, device=h.device
                )
                if cache is None
                else cache["conv2"]
            )
            h2_in = torch.cat([c2_prev, h], dim=2)
            next_c2 = h2_in[:, :, -2:, :]
            h = self.conv2(F.pad(h2_in, (1, 1, 0, 0)))
        else:
            next_c2 = None
            h = self.conv2(F.pad(h, (1, 1, 1, 1)))
        h = F.silu(self.ln2(h.permute(0, 2, 3, 1)))  # (B, T_50, 20, C)

        t_out = h.shape[1]
        h = h.reshape(bsz, t_out, -1)
        h = self.out_ln(self.out_proj(h))
        next_cache = {"conv1": next_c1, "conv2": next_c2} if self.causal else None
        return h, next_cache


class TorchDepthwiseConvModule(nn.Module):
    """Exact PyTorch mirror of `DepthwiseConvModule`."""

    def __init__(self, d_model: int, kernel_size: int = 15, causal: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.causal = causal
        self.pre_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model, padding=0
        )
        self.post_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.pw2 = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, cache: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, _, dim = x.shape
        h = self.pw1(self.pre_ln(x))
        h_a, h_b = torch.chunk(h, 2, dim=-1)
        h = h_a * torch.sigmoid(h_b)

        pad_len = self.kernel_size - 1
        if self.causal:
            if cache is None:
                cache = torch.zeros((bsz, pad_len, dim), dtype=h.dtype, device=h.device)
            h_cat = torch.cat([cache, h], dim=1)
            next_cache = h_cat[:, -pad_len:, :] if pad_len > 0 else cache
            h_conv = self.dw_conv(h_cat.transpose(1, 2)).transpose(1, 2)
        else:
            next_cache = None
            pad_l = pad_len // 2
            pad_r = pad_len - pad_l
            h_padded = F.pad(h.transpose(1, 2), (pad_l, pad_r))
            h_conv = self.dw_conv(h_padded).transpose(1, 2)

        h_conv = self.pw2(F.silu(self.post_ln(h_conv)))
        return h_conv, next_cache


class TorchStreamingMultiHeadAttention(nn.Module):
    """Exact PyTorch mirror of `StreamingMultiHeadAttention`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        causal: bool = False,
        max_cache_frames: int = 100,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.causal = causal
        self.max_cache_frames = max_cache_frames
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.register_buffer(
            "alibi_slopes",
            _alibi_slopes_torch(num_heads, torch.device("cpu")),
            persistent=False,
        )

    def forward(
        self, x: torch.Tensor, cache: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        bsz, t_len, dim = x.shape
        h = self.ln(x)
        q = self.q_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        v = self.v_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        slopes = self.alibi_slopes

        if self.causal:
            w = self.max_cache_frames
            if cache is None:
                k_cache = torch.zeros(
                    (bsz, w, self.num_heads, self.head_dim), dtype=k.dtype, device=k.device
                )
                v_cache = torch.zeros(
                    (bsz, w, self.num_heads, self.head_dim), dtype=v.dtype, device=v.device
                )
                valid_len = torch.zeros((bsz,), dtype=torch.int32, device=k.device)
            else:
                k_cache = cache["k"]
                v_cache = cache["v"]
                valid_len = cache["valid_len"]

            k_all = torch.cat([k_cache, k], dim=1)
            v_all = torch.cat([v_cache, v], dim=1)
            total_k = w + t_len

            q_pos = torch.arange(t_len, dtype=torch.int32, device=x.device).unsqueeze(1) + w
            k_pos = torch.arange(total_k, dtype=torch.int32, device=x.device).unsqueeze(0)
            rel_dist = q_pos - k_pos

            window_ok = (rel_dist >= 0) & (rel_dist <= w)
            min_valid_k = (w - valid_len).view(bsz, 1, 1)
            valid_ok = k_pos.unsqueeze(0) >= min_valid_k
            mask = window_ok.unsqueeze(0) & valid_ok

            alibi = -slopes.view(1, self.num_heads, 1, 1) * torch.clamp(
                rel_dist, min=0
            ).to(torch.float32).view(1, 1, t_len, total_k)

            logits = torch.einsum("bthd,bshd->bhts", q, k_all) * scale + alibi
            logits = logits.masked_fill(~mask.unsqueeze(1), -1e9)
            probs = F.softmax(logits, dim=-1)
            ctx = torch.einsum("bhts,bshd->bthd", probs, v_all)
            next_cache: Optional[Dict[str, torch.Tensor]] = {
                "k": k_all[:, -w:, :, :],
                "v": v_all[:, -w:, :, :],
                "valid_len": torch.clamp(valid_len + t_len, max=w),
            }
        else:
            q_pos = torch.arange(t_len, dtype=torch.int32, device=x.device).unsqueeze(1)
            k_pos = torch.arange(t_len, dtype=torch.int32, device=x.device).unsqueeze(0)
            abs_dist = torch.abs(q_pos - k_pos).to(torch.float32)
            alibi = -slopes.view(1, self.num_heads, 1, 1) * abs_dist.view(1, 1, t_len, t_len)
            logits = torch.einsum("bthd,bshd->bhts", q, k) * scale + alibi
            probs = F.softmax(logits, dim=-1)
            ctx = torch.einsum("bhts,bshd->bthd", probs, v)
            next_cache = None

        out = self.out_proj(ctx.reshape(bsz, t_len, dim))
        return out, next_cache


class TorchFeedForwardModule(nn.Module):
    """Exact PyTorch mirror of `FeedForwardModule`."""

    def __init__(self, d_model: int, expansion: int = 4) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_model * expansion)
        self.fc2 = nn.Linear(d_model * expansion, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.ln(x))))


class TorchConformerBlock(nn.Module):
    """Exact PyTorch mirror of `ConformerBlock`."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        conv_kernel_size: int = 15,
        ffn_expansion: int = 4,
        causal: bool = False,
        max_cache_frames: int = 100,
    ) -> None:
        super().__init__()
        self.causal = causal
        self.ffn1 = TorchFeedForwardModule(d_model, ffn_expansion)
        self.mhsa = TorchStreamingMultiHeadAttention(
            d_model, num_heads, causal=causal, max_cache_frames=max_cache_frames
        )
        self.conv = TorchDepthwiseConvModule(
            d_model, kernel_size=conv_kernel_size, causal=causal
        )
        self.ffn2 = TorchFeedForwardModule(d_model, ffn_expansion)

    def forward(
        self, x: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        attn_cache = None if cache is None else cache.get("attn")
        conv_cache = None if cache is None else cache.get("conv")
        x = x + 0.5 * self.ffn1(x)
        attn_out, next_attn = self.mhsa(x, attn_cache)
        x = x + attn_out
        conv_out, next_conv = self.conv(x, conv_cache)
        x = x + conv_out
        x = x + 0.5 * self.ffn2(x)
        next_cache = {"attn": next_attn, "conv": next_conv} if self.causal else None
        return x, next_cache


class TorchPowersetSCDHead(nn.Module):
    """Exact PyTorch mirror of `PowersetSCDHead`."""

    def __init__(self, in_dim: int, hidden_dim: int = 192, num_classes: int = 7) -> None:
        super().__init__()
        self.final_ln = nn.LayerNorm(in_dim, eps=1e-5)
        self.head_fc = nn.Linear(in_dim, hidden_dim)
        self.powerset_proj = nn.Linear(hidden_dim, num_classes)
        self.scd_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.head_fc(self.final_ln(x)))
        ps_lp = F.log_softmax(self.powerset_proj(h), dim=-1)
        scd_lg = self.scd_proj(h).squeeze(-1)
        return ps_lp, scd_lg


class TorchSincNetBiLSTMSegmenter(nn.Module):
    """Exact PyTorch mirror of `SincNetBiLSTMSegmenter`."""

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model
        acfg = cfg.audio

        self.sinc_conv = TorchSincConv1d(
            out_channels=mcfg.sincnet_out_channels,
            kernel_size=mcfg.sincnet_kernel_size,
            stride=10,
            sample_rate=acfg.sample_rate,
        )
        self.sinc_ln0 = nn.LayerNorm(mcfg.sincnet_out_channels, eps=1e-5)
        self.sinc_conv1 = nn.Conv1d(
            mcfg.sincnet_out_channels, mcfg.sincnet_hidden_channels, kernel_size=5, padding=2
        )
        self.sinc_ln1 = nn.LayerNorm(mcfg.sincnet_hidden_channels, eps=1e-5)
        self.sinc_conv2 = nn.Conv1d(
            mcfg.sincnet_hidden_channels, mcfg.sincnet_hidden_channels, kernel_size=5, padding=2
        )
        self.sinc_ln2 = nn.LayerNorm(mcfg.sincnet_hidden_channels, eps=1e-5)

        self.bilstm_layers = nn.ModuleList()
        in_dim = mcfg.sincnet_hidden_channels
        for _ in range(mcfg.bilstm_num_layers):
            self.bilstm_layers.append(
                nn.LSTM(
                    in_dim,
                    mcfg.bilstm_hidden_size,
                    num_layers=1,
                    bidirectional=True,
                    batch_first=True,
                )
            )
            in_dim = 2 * mcfg.bilstm_hidden_size

        self.mlp_fc1 = nn.Linear(in_dim, mcfg.mlp_hidden_dim)
        self.mlp_fc2 = nn.Linear(mcfg.mlp_hidden_dim, mcfg.mlp_hidden_dim)
        self.powerset_proj = nn.Linear(mcfg.mlp_hidden_dim, mcfg.num_powerset_classes)
        self.scd_proj = nn.Linear(mcfg.mlp_hidden_dim, 1)

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        del cache
        rms = torch.sqrt(torch.mean(waveform * waveform, dim=-1, keepdim=True) + 1e-8)
        x = (waveform / rms).unsqueeze(1)  # (B, 1, T_wav)

        h = torch.abs(self.sinc_conv(x))
        h = F.max_pool1d(h, kernel_size=4, stride=4)
        h = F.leaky_relu(self.sinc_ln0(h.transpose(1, 2)), negative_slope=0.01).transpose(1, 2)

        h = F.max_pool1d(self.sinc_conv1(h), kernel_size=4, stride=4)
        h = F.leaky_relu(self.sinc_ln1(h.transpose(1, 2)), negative_slope=0.01).transpose(1, 2)

        h = F.max_pool1d(self.sinc_conv2(h), kernel_size=2, stride=2)
        h = F.leaky_relu(self.sinc_ln2(h.transpose(1, 2)), negative_slope=0.01)  # (B, T_50, C)

        for lstm in self.bilstm_layers:
            h, _ = lstm(h)

        h = F.leaky_relu(self.mlp_fc1(h), negative_slope=0.01)
        h = F.leaky_relu(self.mlp_fc2(h), negative_slope=0.01)
        ps_lp = F.log_softmax(self.powerset_proj(h), dim=-1)
        scd_lg = self.scd_proj(h).squeeze(-1)
        return {"powerset_log_probs": ps_lp, "scd_logits": scd_lg}, None


class TorchFbankConformerSegmenter(nn.Module):
    """Exact PyTorch mirror of `FbankConformerSegmenter` (small, base, causal)."""

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        acfg = cfg.audio
        mcfg = cfg.model

        self.fbank = TorchLogMelFbank(
            sample_rate=acfg.sample_rate,
            n_fft=acfg.n_fft,
            win_length=acfg.win_length,
            hop_length=acfg.hop_length,
            n_mels=acfg.n_mels,
            fmin=acfg.fmin,
            fmax=acfg.fmax,
            eps=acfg.eps,
            causal=mcfg.causal,
        )
        self.subsampling = TorchConv2dSubsampling2x(
            d_model=mcfg.d_model,
            channels=mcfg.subsampling_channels,
            n_mels=acfg.n_mels,
            causal=mcfg.causal,
        )
        self.blocks = nn.ModuleList(
            [
                TorchConformerBlock(
                    d_model=mcfg.d_model,
                    num_heads=mcfg.num_heads,
                    conv_kernel_size=mcfg.conv_kernel_size,
                    ffn_expansion=mcfg.ffn_expansion,
                    causal=mcfg.causal,
                    max_cache_frames=mcfg.max_cache_frames,
                )
                for _ in range(mcfg.num_layers)
            ]
        )
        self.head = TorchPowersetSCDHead(
            in_dim=mcfg.d_model,
            hidden_dim=mcfg.head_hidden_dim,
            num_classes=mcfg.num_powerset_classes,
        )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        mcfg = self.cfg.model
        wav_cache = None if cache is None else cache.get("wav")
        sub_cache = None if cache is None else cache.get("sub")
        blk_caches = None if cache is None else cache.get("blocks")

        fb, next_wav = self.fbank(waveform, wav_cache=wav_cache)
        h, next_sub = self.subsampling(fb, cache=sub_cache)

        next_blocks: Dict[str, Any] = {}
        for idx, blk in enumerate(self.blocks):
            b_cache = None if blk_caches is None else blk_caches.get(f"block_{idx}")
            h, next_b = blk(h, cache=b_cache)
            if mcfg.causal:
                next_blocks[f"block_{idx}"] = next_b

        ps_lp, scd_lg = self.head(h)
        next_cache = (
            {"wav": next_wav, "sub": next_sub, "blocks": next_blocks}
            if mcfg.causal
            else None
        )
        return {"powerset_log_probs": ps_lp, "scd_logits": scd_lg}, next_cache


class TorchSERes2Block2D(nn.Module):
    """Exact PyTorch mirror of `SERes2Block2D`."""

    def __init__(
        self,
        in_channels: int,
        channels: int,
        stride: Tuple[int, int] = (1, 1),
        scale: int = 4,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        self.scale = scale
        width = channels // scale
        self.conv1 = nn.Conv2d(
            in_channels, channels, kernel_size=(3, 3), stride=stride, padding=(1, 1), bias=False
        )
        self.ln1 = nn.LayerNorm(channels, eps=1e-5)
        self.res2_convs = nn.ModuleList(
            [
                nn.Conv2d(
                    width, width, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
                )
                for _ in range(scale - 1)
            ]
        )
        self.res2_lns = nn.ModuleList(
            [nn.LayerNorm(width, eps=1e-5) for _ in range(scale - 1)]
        )
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False)
        self.ln3 = nn.LayerNorm(channels, eps=1e-5)
        se_hidden = max(channels // se_reduction, 8)
        self.se_fc1 = nn.Linear(channels, se_hidden)
        self.se_fc2 = nn.Linear(se_hidden, channels)

        if stride != (1, 1) or in_channels != channels:
            self.shortcut_conv: Optional[nn.Conv2d] = nn.Conv2d(
                in_channels, channels, kernel_size=(1, 1), stride=stride, bias=False
            )
            self.shortcut_ln: Optional[nn.LayerNorm] = nn.LayerNorm(channels, eps=1e-5)
        else:
            self.shortcut_conv = None
            self.shortcut_ln = None

    @staticmethod
    def _ln_nchw(x: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
        return ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self._ln_nchw(self.conv1(x), self.ln1))
        splits = torch.chunk(h, self.scale, dim=1)
        ys: List[torch.Tensor] = [splits[0]]
        for idx in range(1, self.scale):
            cur = splits[idx] if idx == 1 else (splits[idx] + ys[-1])
            cur = F.silu(self._ln_nchw(self.res2_convs[idx - 1](cur), self.res2_lns[idx - 1]))
            ys.append(cur)
        h = torch.cat(ys, dim=1)
        h = self._ln_nchw(self.conv3(h), self.ln3)

        # Frame-level SE pooling over frequency (dim=3 in NCHW: B, C, T, F)
        se = h.mean(dim=3, keepdim=True).permute(0, 2, 3, 1)  # (B, T, 1, C)
        se = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(se)))).permute(0, 3, 1, 2)
        h = h * se

        if self.shortcut_conv is not None and self.shortcut_ln is not None:
            residual = self._ln_nchw(self.shortcut_conv(x), self.shortcut_ln)
        else:
            residual = x
        return F.silu(h + residual)


class TorchERes2ConformerSegmenter(nn.Module):
    """Exact PyTorch mirror of `ERes2ConformerSegmenter`."""

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        acfg = cfg.audio
        mcfg = cfg.model
        channels = list(mcfg.eres2_channels)
        num_blocks = list(mcfg.eres2_num_blocks)
        stage_strides = [(1, 2), (2, 2), (1, 2)]

        self.fbank = TorchLogMelFbank(
            sample_rate=acfg.sample_rate,
            n_fft=acfg.n_fft,
            win_length=acfg.win_length,
            hop_length=acfg.hop_length,
            n_mels=acfg.n_mels,
            fmin=acfg.fmin,
            fmax=acfg.fmax,
            eps=acfg.eps,
            causal=False,
        )
        self.stem_conv = nn.Conv2d(1, channels[0], kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.stem_ln = nn.LayerNorm(channels[0], eps=1e-5)

        self.stages = nn.ModuleList()
        in_ch = channels[0]
        for ch, n_blk, st in zip(channels, num_blocks, stage_strides):
            stage_blks = nn.ModuleList()
            for b_idx in range(n_blk):
                stride = st if b_idx == 0 else (1, 1)
                stage_blks.append(
                    TorchSERes2Block2D(
                        in_channels=in_ch,
                        channels=ch,
                        stride=stride,
                        scale=mcfg.eres2_scale,
                        se_reduction=mcfg.eres2_se_reduction,
                    )
                )
                in_ch = ch
            self.stages.append(stage_blks)

        self.mfa_s1_align = nn.Conv2d(
            channels[1], channels[1], kernel_size=(3, 3), stride=(1, 2), padding=(1, 1), bias=False
        )
        self.mfa_s1_ln = nn.LayerNorm(channels[1], eps=1e-5)
        f_final = acfg.n_mels // 8  # 10
        self.mfa_proj = nn.Linear(f_final * (channels[1] + channels[2]), mcfg.d_model)
        self.mfa_ln = nn.LayerNorm(mcfg.d_model, eps=1e-5)

        self.blocks = nn.ModuleList(
            [
                TorchConformerBlock(
                    d_model=mcfg.d_model,
                    num_heads=mcfg.num_heads,
                    conv_kernel_size=mcfg.conv_kernel_size,
                    ffn_expansion=mcfg.ffn_expansion,
                    causal=False,
                )
                for _ in range(mcfg.num_layers)
            ]
        )
        self.head = TorchPowersetSCDHead(
            in_dim=mcfg.d_model,
            hidden_dim=mcfg.head_hidden_dim,
            num_classes=mcfg.num_powerset_classes,
        )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        del cache
        bsz = waveform.shape[0]
        fb, _ = self.fbank(waveform)
        h = fb.unsqueeze(1)  # (B, 1, 2M, 80)
        h = F.silu(self.stem_ln(self.stem_conv(h).permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

        stage_outs: List[torch.Tensor] = []
        for stage in self.stages:
            for blk in stage:
                h = blk(h)
            stage_outs.append(h)

        s1 = self.mfa_s1_align(stage_outs[1])
        s1 = F.silu(self.mfa_s1_ln(s1.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        fused = torch.cat([s1, stage_outs[2]], dim=1)  # (B, C1+C2, M, 10)
        # Convert NCHW -> NHWC (B, M, 10, C1+C2) before flatten to match Flax layout!
        fused_nhwc = fused.permute(0, 2, 3, 1)
        t_out = fused_nhwc.shape[1]
        h_seq = self.mfa_ln(self.mfa_proj(fused_nhwc.reshape(bsz, t_out, -1)))

        for blk in self.blocks:
            h_seq, _ = blk(h_seq)
        ps_lp, scd_lg = self.head(h_seq)
        return {"powerset_log_probs": ps_lp, "scd_logits": scd_lg}, None


class TorchWhisperEncoderLayer(nn.Module):
    """Exact PyTorch mirror of `WhisperEncoderLayer`."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.self_attn_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.final_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_len, dim = x.shape
        scale = 1.0 / math.sqrt(float(self.head_dim))

        residual = x
        h = self.self_attn_layer_norm(x)
        q = self.q_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        v = self.v_proj(h).reshape(bsz, t_len, self.num_heads, self.head_dim)
        logits = torch.einsum("bthd,bshd->bhts", q, k) * scale
        probs = F.softmax(logits, dim=-1)
        ctx = torch.einsum("bhts,bshd->bthd", probs, v).reshape(bsz, t_len, dim)
        x = residual + self.out_proj(ctx)

        residual = x
        h = self.final_layer_norm(x)
        h = self.fc2(F.gelu(self.fc1(h), approximate="none"))
        return residual + h


class TorchWhisperAudioEncoder(nn.Module):
    """Exact PyTorch mirror of `WhisperAudioEncoder`."""

    def __init__(
        self,
        d_model: int = 384,
        num_layers: int = 4,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        max_source_positions: int = 1500,
    ) -> None:
        super().__init__()
        self.max_source_positions = max_source_positions
        self.conv1 = nn.Conv1d(80, d_model, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Parameter(torch.zeros(max_source_positions, d_model))
        self.layers = nn.ModuleList(
            [TorchWhisperEncoderLayer(d_model, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(log_mel.transpose(1, 2)), approximate="none")
        h = F.gelu(self.conv2(h), approximate="none").transpose(1, 2)
        t_len = h.shape[1]
        pos_idx = torch.arange(t_len, device=h.device) % self.max_source_positions
        h = h + self.embed_positions[pos_idx].unsqueeze(0)
        for layer in self.layers:
            h = layer(h)
        return self.layer_norm(h)


class TorchWhisperEncoderPowersetSegmenter(nn.Module):
    """Exact PyTorch mirror of `WhisperEncoderPowersetSegmenter`."""

    def __init__(self, cfg: FlaxSegmentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model
        self.whisper_fbank = TorchWhisperLogMelFbank(
            sample_rate=cfg.audio.sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=80,
        )
        self.whisper_encoder = TorchWhisperAudioEncoder(
            d_model=mcfg.whisper_d_model,
            num_layers=mcfg.whisper_encoder_layers,
            num_heads=mcfg.whisper_encoder_heads,
            ffn_dim=mcfg.whisper_encoder_ffn_dim,
            max_source_positions=mcfg.whisper_max_source_positions,
        )
        self.enc_proj = nn.Linear(mcfg.whisper_d_model, mcfg.whisper_head_dim)
        self.enc_proj_ln = nn.LayerNorm(mcfg.whisper_head_dim, eps=1e-5)
        self.head_blocks = nn.ModuleList(
            [
                TorchConformerBlock(
                    d_model=mcfg.whisper_head_dim,
                    num_heads=mcfg.num_heads,
                    conv_kernel_size=mcfg.conv_kernel_size,
                    ffn_expansion=mcfg.ffn_expansion,
                    causal=False,
                )
                for _ in range(mcfg.whisper_head_layers)
            ]
        )
        self.head = TorchPowersetSCDHead(
            in_dim=mcfg.whisper_head_dim,
            hidden_dim=mcfg.head_hidden_dim,
            num_classes=mcfg.num_powerset_classes,
        )

    def forward(
        self, waveform: torch.Tensor, cache: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        del cache
        log_mel = self.whisper_fbank(waveform)
        enc_h = self.whisper_encoder(log_mel)
        h = self.enc_proj_ln(self.enc_proj(enc_h))
        for blk in self.head_blocks:
            h, _ = blk(h)
        ps_lp, scd_lg = self.head(h)
        return {"powerset_log_probs": ps_lp, "scd_logits": scd_lg}, None


def build_torch_model(cfg: FlaxSegmentConfig) -> nn.Module:
    """Instantiate the standalone Pure-PyTorch model for any of the 6 architectures."""
    cfg.validate()
    arch = cfg.model.architecture
    if arch == "sincnet_bilstm":
        return TorchSincNetBiLSTMSegmenter(cfg)
    if arch in ("fbank_conformer_small", "fbank_conformer_base", "fbank_conformer_causal"):
        return TorchFbankConformerSegmenter(cfg)
    if arch == "eres2_conformer_seg":
        return TorchERes2ConformerSegmenter(cfg)
    if arch == "whisper_enc_powerset":
        return TorchWhisperEncoderPowersetSegmenter(cfg)
    raise ValueError(f"Unknown architecture: {arch!r}")


def init_torch_streaming_cache(
    cfg: FlaxSegmentConfig,
    batch_size: int = 1,
    device: Union[str, torch.device] = "cpu",
) -> Optional[Dict[str, Any]]:
    """Allocate zero-initialized PyTorch streaming cache for `fbank_conformer_causal`."""
    mcfg = cfg.model
    acfg = cfg.audio
    if not mcfg.causal or mcfg.architecture != "fbank_conformer_causal":
        return None
    dev = torch.device(device)
    head_dim = mcfg.d_model // mcfg.num_heads
    pad_wav = acfg.win_length - acfg.hop_length
    f_mid = acfg.n_mels // 2
    blocks: Dict[str, Any] = {}
    for idx in range(mcfg.num_layers):
        blocks[f"block_{idx}"] = {
            "attn": {
                "k": torch.zeros(
                    (batch_size, mcfg.max_cache_frames, mcfg.num_heads, head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                "v": torch.zeros(
                    (batch_size, mcfg.max_cache_frames, mcfg.num_heads, head_dim),
                    dtype=torch.float32,
                    device=dev,
                ),
                "valid_len": torch.zeros((batch_size,), dtype=torch.int32, device=dev),
            },
            "conv": torch.zeros(
                (batch_size, mcfg.conv_kernel_size - 1, mcfg.d_model),
                dtype=torch.float32,
                device=dev,
            ),
        }
    return {
        "wav": torch.zeros((batch_size, pad_wav), dtype=torch.float32, device=dev),
        "sub": {
            "conv1": torch.zeros(
                (batch_size, 1, 1, acfg.n_mels), dtype=torch.float32, device=dev
            ),
            "conv2": torch.zeros(
                (batch_size, mcfg.subsampling_channels, 2, f_mid),
                dtype=torch.float32,
                device=dev,
            ),
        },
        "blocks": blocks,
    }


class TorchSegmenter:
    """Zero-JAX standalone PyTorch inference wrapper loading `config.json` + `model.safetensors`."""

    def __init__(
        self,
        model: nn.Module,
        cfg: FlaxSegmentConfig,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @classmethod
    def from_pretrained(
        cls,
        model_dir_or_repo: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        revision: Optional[str] = None,
    ) -> "TorchSegmenter":
        """Load a FlaxSegment PyTorch bundle from a local directory or HF Hub repo."""
        from safetensors.torch import load_file

        path = Path(model_dir_or_repo)
        if not path.is_dir():
            from flaxsegment.hub import download_model_bundle

            path = download_model_bundle(str(model_dir_or_repo), revision=revision)

        cfg_json = path / "config.json"
        cfg_yml = path / "config.yml"
        if cfg_json.exists():
            cfg = FlaxSegmentConfig.load_json(cfg_json)
        elif cfg_yml.exists():
            cfg = FlaxSegmentConfig.load_yaml(cfg_yml)
        else:
            raise FileNotFoundError(
                f"Neither config.json nor config.yml found in {path}"
            )

        st_path = path / "model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"Expected {st_path} in {path}")

        model = build_torch_model(cfg)
        state = load_file(str(st_path), device="cpu")
        model.load_state_dict(state, strict=True)
        return cls(model=model, cfg=cfg, device=device)

    @torch.no_grad()
    def predict_chunk(
        self,
        waveform: np.ndarray,
        cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
        """Run forward pass on `(B, T_wav)` or `(T_wav,)` audio."""
        arr = np.asarray(waveform, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        padded, orig_len = pad_waveform_to_stride(arr, self.cfg.audio.frame_stride_samples)
        expected_frames = max(1, orig_len // self.cfg.audio.frame_stride_samples)
        x = torch.from_numpy(padded).to(self.device)
        outs, next_cache = self.model(x, cache=cache)
        ps_lp = outs["powerset_log_probs"].cpu().numpy()
        scd_lg = outs["scd_logits"].cpu().numpy()
        if orig_len % self.cfg.audio.frame_stride_samples == 0 and orig_len > 0:
            ps_lp = ps_lp[:, :expected_frames, :]
            scd_lg = scd_lg[:, :expected_frames]
        if squeeze:
            return ps_lp[0], scd_lg[0], next_cache
        return ps_lp, scd_lg, next_cache

    def init_stream_state(self, batch_size: int = 1) -> Optional[Dict[str, Any]]:
        return init_torch_streaming_cache(
            self.cfg, batch_size=batch_size, device=self.device
        )

    def segment_audio(
        self,
        audio_or_path: Union[str, Path, np.ndarray],
        *,
        sample_rate: Optional[int] = None,
        chunk_duration_sec: float = 10.0,
        step_duration_sec: float = 1.0,
        batch_size: int = 8,
        **kwargs: Any,
    ) -> SegmentationResult:
        wav = load_audio_16k(
            audio_or_path, sample_rate=sample_rate, target_sr=self.cfg.audio.sample_rate
        )

        def _predict_batch(batch_wav: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ps_lp, scd_lg, _ = self.predict_chunk(batch_wav)
            return ps_lp, scd_lg

        return segment_audio(
            _predict_batch,
            wav,
            sample_rate=self.cfg.audio.sample_rate,
            chunk_duration_sec=chunk_duration_sec,
            step_duration_sec=step_duration_sec,
            batch_size=batch_size,
            **kwargs,
        )

    @staticmethod
    def powerset_to_multilabel(
        powerset_log_probs: np.ndarray, *, soft: bool = True
    ) -> np.ndarray:
        return powerset_to_multilabel(powerset_log_probs, is_log_probs=True, soft=soft)

    @staticmethod
    def extract_vad(powerset_log_probs: np.ndarray, **kwargs: Any):
        return extract_vad(powerset_log_probs, is_log_probs=True, **kwargs)

    @staticmethod
    def extract_osd(powerset_log_probs: np.ndarray, **kwargs: Any):
        return extract_osd(powerset_log_probs, is_log_probs=True, **kwargs)

    @staticmethod
    def extract_scd(scd_logits: np.ndarray, **kwargs: Any):
        return extract_scd(scd_logits, is_logits=True, **kwargs)

    @staticmethod
    def to_rttm(result: SegmentationResult, uri: str = "recording") -> str:
        return to_rttm(result.speaker_segments, uri=uri)

    @staticmethod
    def to_pyannote_compatible_curves(result: SegmentationResult) -> Dict[str, Any]:
        return to_pyannote_compatible_curves(result)
