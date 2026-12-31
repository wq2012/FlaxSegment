"""Pure-NumPy audio loading and deterministic log-Mel feature frontends.

Design principles:
  - Zero JAX / PyTorch dependency for lightweight end-user installation.
  - Lazy `soundfile` import so importing `flaxsegment` never fails if
    system `libsndfile` is unavailable.
  - Fixed-basis Conv1D DFT kernels (`build_dft_conv_kernels`) + Slaney Mel
    filterbank (`build_mel_filterbank`) shared verbatim across NumPy, JAX,
    PyTorch, and ONNX for `< 1e-5` cross-framework numerical parity and clean
    ONNX opset-17 export without complex-FFT ops.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, Union
import wave

import numpy as np
from scipy.signal import resample_poly


def load_audio_16k(
    audio_or_path: Union[str, Path, np.ndarray],
    *,
    sample_rate: Optional[int] = None,
    target_sr: int = 16000,
) -> np.ndarray:
    """Load mono float32 waveform resampled to `target_sr` (default 16 kHz)."""
    if isinstance(audio_or_path, (str, Path)):
        path = Path(audio_or_path)
        try:
            import soundfile as sf  # Lazy import

            wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception:
            # Fallback to stdlib wave reader for uncompressed PCM WAV files.
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sampwidth == 2:
                wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                wav = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
            if n_channels > 1:
                wav = wav.reshape(-1, n_channels)
    else:
        wav = np.asarray(audio_or_path, dtype=np.float32)
        sr = int(sample_rate or target_sr)

    if wav.ndim == 2:
        wav = np.mean(wav, axis=-1)
    elif wav.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {wav.shape}")

    wav = np.asarray(wav, dtype=np.float32)
    if sr != target_sr and wav.size > 0:
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav


def pad_waveform_to_stride(
    waveform: np.ndarray,
    frame_stride: int = 320,
) -> Tuple[np.ndarray, int]:
    """Right-pad `(B, T)` or `(T,)` waveform to a non-empty multiple of `frame_stride`."""
    arr = np.asarray(waveform, dtype=np.float32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    orig_len = arr.shape[1]
    if orig_len == 0:
        pad = frame_stride
    else:
        pad = (-orig_len) % frame_stride
    if pad > 0:
        arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
    out = arr[0] if squeeze else arr
    return out, orig_len


def _hz_to_mel_slaney(freqs_hz: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    freqs = np.asarray(freqs_hz, dtype=np.float64)
    mels = (freqs - f_min) / f_sp
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mels_arr
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    fmin: float = 20.0,
    fmax: Optional[float] = 7600.0,
    norm: Optional[str] = "slaney",
) -> np.ndarray:
    """Build `(n_fft // 2 + 1, n_mels)` float32 Slaney Mel filterbank matrix."""
    if fmax is None:
        fmax = float(sample_rate) / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)

    min_mel = float(_hz_to_mel_slaney(np.array([fmin]))[0])
    max_mel = float(_hz_to_mel_slaney(np.array([fmax]))[0])
    mels = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    mel_f = _mel_to_hz_slaney(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[None, :] - fft_freqs[:, None]
    weights = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[:, i] / np.maximum(fdiff[i], 1e-12)
        upper = ramps[:, i + 2] / np.maximum(fdiff[i + 1], 1e-12)
        weights[:, i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
        weights *= enorm[None, :]

    return weights.astype(np.float32)


def make_periodic_hann(win_length: int) -> np.ndarray:
    """Periodic Hann window matching `torch.hann_window(win_length, periodic=True)`."""
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(win_length))).astype(np.float32)


def build_dft_conv_kernels(
    n_fft: int = 512,
    win_length: int = 400,
) -> np.ndarray:
    """Build real+imag windowed DFT basis of shape `(win_length, 1, 2 * (n_fft // 2 + 1))`.

    Applying a 1D VALID convolution with stride `hop_length` using this fixed kernel
    produces `[Re(X_0), ..., Re(X_{F-1}), Im(X_0), ..., Im(X_{F-1})]` identically to
    zero-padded `rfft(frame * hann, n=n_fft)` across NumPy, JAX, PyTorch, and ONNX.
    """
    n_freqs = n_fft // 2 + 1
    window = make_periodic_hann(win_length).astype(np.float64)
    n = np.arange(win_length, dtype=np.float64)[:, None]  # (W, 1)
    k = np.arange(n_freqs, dtype=np.float64)[None, :]  # (1, F)
    angles = 2.0 * np.pi * n * k / float(n_fft)
    cos_basis = window[:, None] * np.cos(angles)  # (W, F)
    sin_basis = window[:, None] * (-np.sin(angles))  # (W, F)
    basis = np.concatenate([cos_basis, sin_basis], axis=-1)  # (W, 2F)
    return basis[:, None, :].astype(np.float32)


def compute_log_mel_fbank_numpy(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
    fmin: float = 20.0,
    fmax: float = 7600.0,
    eps: float = 1e-6,
    causal: bool = False,
    wav_cache: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pure-NumPy 80-dim log-Mel Fbank with exact JAX/PyTorch/ONNX parity.

    For waveform length `T_wav = 320 * M`, outputs `(B, 2 * M, n_mels)` (100 Hz).
    """
    wav = np.asarray(waveform, dtype=np.float32)
    squeeze = wav.ndim == 1
    if squeeze:
        wav = wav[None, :]

    bsz = wav.shape[0]
    pad_total = win_length - hop_length  # 240
    next_cache: Optional[np.ndarray] = None

    if causal:
        if wav_cache is None:
            cache = np.zeros((bsz, pad_total), dtype=np.float32)
        else:
            cache = np.asarray(wav_cache, dtype=np.float32)
        padded = np.concatenate([cache, wav], axis=1)
        next_cache = padded[:, -pad_total:] if pad_total > 0 else cache
    else:
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padded = np.pad(wav, ((0, 0), (pad_left, pad_right)), mode="constant")

    n_samples = padded.shape[1]
    n_frames = (n_samples - win_length) // hop_length + 1
    # Strided frame extraction: (B, n_frames, win_length)
    frames = np.stack(
        [
            padded[:, i * hop_length : i * hop_length + win_length]
            for i in range(n_frames)
        ],
        axis=1,
    )
    dft_kernel = build_dft_conv_kernels(n_fft=n_fft, win_length=win_length)[:, 0, :]  # (W, 2F)
    spec_ri = frames @ dft_kernel  # (B, T, 2F)
    n_freqs = n_fft // 2 + 1
    real = spec_ri[..., :n_freqs]
    imag = spec_ri[..., n_freqs:]
    power = real * real + imag * imag

    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        norm="slaney",
    )
    mel = np.matmul(power, mel_fb)
    log_mel = np.log(mel + eps).astype(np.float32)
    if squeeze:
        log_mel = log_mel[0]
        if next_cache is not None:
            next_cache = next_cache[0]
    return log_mel, next_cache


def compute_whisper_log_mel_numpy(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    win_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
) -> np.ndarray:
    """Pure-NumPy Whisper-exact 80-dim log-Mel spectrogram `(B, T_wav // 160, 80)`."""
    wav = np.asarray(waveform, dtype=np.float32)
    squeeze = wav.ndim == 1
    if squeeze:
        wav = wav[None, :]
    pad = n_fft // 2  # 200
    if wav.shape[1] > pad:
        left = wav[:, pad:0:-1]
        right = wav[:, -2 : -(pad + 2) : -1]
        padded = np.concatenate([left, wav, right], axis=1)
    else:
        padded = np.pad(wav, ((0, 0), (pad, pad)), mode="reflect")

    n_frames = (padded.shape[1] - win_length) // hop_length + 1
    frames = np.stack(
        [
            padded[:, i * hop_length : i * hop_length + win_length]
            for i in range(n_frames)
        ],
        axis=1,
    )
    # Whisper drops the final boundary frame so 160,000 samples -> 1,000 frames.
    frames = frames[:, :-1, :]
    dft_kernel = build_dft_conv_kernels(n_fft=n_fft, win_length=win_length)[:, 0, :]
    spec_ri = frames @ dft_kernel
    n_freqs = n_fft // 2 + 1
    power = spec_ri[..., :n_freqs] ** 2 + spec_ri[..., n_freqs:] ** 2
    mel_fb = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=0.0,
        fmax=float(sample_rate) / 2.0,
        norm="slaney",
    )
    mel = np.matmul(power, mel_fb)
    log_spec = np.log10(np.maximum(mel, 1e-10))
    max_val = np.max(log_spec, axis=(1, 2), keepdims=True)
    log_spec = np.maximum(log_spec, max_val - 8.0)
    log_spec = ((log_spec + 4.0) / 4.0).astype(np.float32)
    return log_spec[0] if squeeze else log_spec
