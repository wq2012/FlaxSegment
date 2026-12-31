"""7-class powerset segmentation utilities, decoding, stitching, and RTTM/pyannote export.

Unified 50 Hz (20 ms/frame) powerset class convention:
    0 -> silence          (0, 0, 0)
    1 -> speaker 0        (1, 0, 0)
    2 -> speaker 1        (0, 1, 0)
    3 -> speaker 2        (0, 0, 1)
    4 -> speakers 0 + 1   (1, 1, 0)
    5 -> speakers 0 + 2   (1, 0, 1)
    6 -> speakers 1 + 2   (0, 1, 1)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

POWERSET_MAPPING: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],  # 0: silence
        [1.0, 0.0, 0.0],  # 1: spk 0
        [0.0, 1.0, 0.0],  # 2: spk 1
        [0.0, 0.0, 1.0],  # 3: spk 2
        [1.0, 1.0, 0.0],  # 4: spk 0 + 1
        [1.0, 0.0, 1.0],  # 5: spk 0 + 2
        [0.0, 1.0, 1.0],  # 6: spk 1 + 2
    ],
    dtype=np.float32,
)

# All 6 permutations of the 3 local speaker slots mapped to powerset class indices.
# Row p gives the new powerset class index when speaker slot s is mapped to perm[s].
POWERSET_PERMUTATION_TABLE: np.ndarray = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6],  # (0, 1, 2)
        [0, 1, 3, 2, 5, 4, 6],  # (0, 2, 1)
        [0, 2, 1, 3, 4, 6, 5],  # (1, 0, 2)
        [0, 2, 3, 1, 6, 4, 5],  # (1, 2, 0)
        [0, 3, 1, 2, 5, 6, 4],  # (2, 0, 1)
        [0, 3, 2, 1, 6, 5, 4],  # (2, 1, 0)
    ],
    dtype=np.int32,
)


@dataclass(frozen=True)
class Segment:
    """A labeled time interval in seconds."""

    start: float
    end: float
    label: str = "SPEECH"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SegmentationResult:
    """Output of `segment_audio()` over an arbitrary-length 16 kHz recording."""

    duration_sec: float
    frame_duration_sec: float
    chunk_duration_sec: float
    step_duration_sec: float
    chunk_starts: np.ndarray  # (N_chunks,) float32
    chunk_powerset_probs: np.ndarray  # (N_chunks, T_chunk, 7) float32
    chunk_multilabel_probs: np.ndarray  # (N_chunks, T_chunk, 3) float32
    chunk_scd_probs: np.ndarray  # (N_chunks, T_chunk) float32
    multilabel_probs: np.ndarray  # (T_total, 3) float32
    vad_probs: np.ndarray  # (T_total,) float32
    osd_probs: np.ndarray  # (T_total,) float32
    scd_probs: np.ndarray  # (T_total,) float32
    vad_segments: List[Segment]
    osd_segments: List[Segment]
    speaker_segments: List[Segment]
    scd_timestamps: List[float]

    def to_rttm(self, uri: str = "recording") -> str:
        return to_rttm(self.speaker_segments, uri=uri)

    def to_pyannote_compatible_curves(self) -> Dict[str, Any]:
        return to_pyannote_compatible_curves(self)


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def powerset_to_probs(
    powerset_scores: np.ndarray,
    *,
    is_log_probs: bool = True,
) -> np.ndarray:
    """Convert `(..., 7)` powerset log-probabilities or probabilities to probabilities."""
    arr = np.asarray(powerset_scores, dtype=np.float32)
    if is_log_probs:
        return _softmax_np(arr, axis=-1).astype(np.float32)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def powerset_to_multilabel(
    powerset_scores: np.ndarray,
    *,
    is_log_probs: bool = True,
    soft: bool = True,
) -> np.ndarray:
    """Convert `(..., 7)` powerset scores to `(..., 3)` per-speaker activity probabilities."""
    probs = powerset_to_probs(powerset_scores, is_log_probs=is_log_probs)
    if not soft:
        idx = np.argmax(probs, axis=-1)
        return POWERSET_MAPPING[idx].astype(np.float32)
    return np.matmul(probs, POWERSET_MAPPING).astype(np.float32)


def multilabel_to_powerset(multilabel: np.ndarray) -> np.ndarray:
    """Convert binary `(..., 3)` speaker activity to integer powerset class IDs in `0..6`.

    If >2 speakers are simultaneously active, keeps the first two active slots.
    """
    arr = (np.asarray(multilabel) > 0.5).astype(np.int32)
    s0, s1, s2 = arr[..., 0], arr[..., 1], arr[..., 2]
    out = np.zeros(arr.shape[:-1], dtype=np.int32)
    out = np.where((s0 == 1) & (s1 == 0) & (s2 == 0), 1, out)
    out = np.where((s0 == 0) & (s1 == 1) & (s2 == 0), 2, out)
    out = np.where((s0 == 0) & (s1 == 0) & (s2 == 1), 3, out)
    out = np.where((s0 == 1) & (s1 == 1), 4, out)
    out = np.where((s0 == 1) & (s1 == 0) & (s2 == 1), 5, out)
    out = np.where((s0 == 0) & (s1 == 1) & (s2 == 1), 6, out)
    return out


def binarize_curve(
    probs: np.ndarray,
    *,
    frame_duration_sec: float = 0.02,
    onset: float = 0.5,
    offset: float = 0.5,
    min_duration_on: float = 0.0,
    min_duration_off: float = 0.0,
    label: str = "SPEECH",
) -> List[Segment]:
    """Hysteresis binarization of a 1D probability curve into sorted `Segment`s."""
    arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        return []

    raw_intervals: List[Tuple[float, float]] = []
    active = False
    start_idx = 0
    for i in range(n):
        p = float(arr[i])
        if not active and p >= onset:
            active = True
            start_idx = i
        elif active and p < offset:
            active = False
            raw_intervals.append((start_idx * frame_duration_sec, i * frame_duration_sec))
    if active:
        raw_intervals.append((start_idx * frame_duration_sec, n * frame_duration_sec))

    if not raw_intervals:
        return []

    # Bridge short gaps (< min_duration_off)
    merged: List[Tuple[float, float]] = [raw_intervals[0]]
    for s, e in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < min_duration_off:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    # Drop short segments (< min_duration_on)
    return [
        Segment(start=round(s, 4), end=round(e, 4), label=label)
        for s, e in merged
        if (e - s) >= min_duration_on
    ]


def extract_vad(
    powerset_scores: np.ndarray,
    *,
    is_log_probs: bool = True,
    frame_duration_sec: float = 0.02,
    onset: float = 0.5,
    offset: float = 0.5,
    min_duration_on: float = 0.05,
    min_duration_off: float = 0.05,
) -> Tuple[np.ndarray, List[Segment]]:
    """Extract frame-level VAD probabilities `(T,)` and speech segments from powerset scores."""
    probs = powerset_to_probs(powerset_scores, is_log_probs=is_log_probs)
    vad_probs = np.clip(1.0 - probs[..., 0], 0.0, 1.0).astype(np.float32)
    if vad_probs.ndim == 1:
        segs = binarize_curve(
            vad_probs,
            frame_duration_sec=frame_duration_sec,
            onset=onset,
            offset=offset,
            min_duration_on=min_duration_on,
            min_duration_off=min_duration_off,
            label="SPEECH",
        )
    else:
        segs = binarize_curve(
            vad_probs[0],
            frame_duration_sec=frame_duration_sec,
            onset=onset,
            offset=offset,
            min_duration_on=min_duration_on,
            min_duration_off=min_duration_off,
            label="SPEECH",
        )
    return vad_probs, segs


def extract_osd(
    powerset_scores: np.ndarray,
    *,
    is_log_probs: bool = True,
    frame_duration_sec: float = 0.02,
    onset: float = 0.5,
    offset: float = 0.5,
    min_duration_on: float = 0.05,
    min_duration_off: float = 0.05,
) -> Tuple[np.ndarray, List[Segment]]:
    """Extract frame-level Overlapped Speech Detection (OSD) probabilities and segments."""
    probs = powerset_to_probs(powerset_scores, is_log_probs=is_log_probs)
    osd_probs = np.clip(np.sum(probs[..., 4:7], axis=-1), 0.0, 1.0).astype(np.float32)
    curve = osd_probs if osd_probs.ndim == 1 else osd_probs[0]
    segs = binarize_curve(
        curve,
        frame_duration_sec=frame_duration_sec,
        onset=onset,
        offset=offset,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
        label="OVERLAP",
    )
    return osd_probs, segs


def extract_scd(
    scd_scores: np.ndarray,
    *,
    is_logits: bool = True,
    frame_duration_sec: float = 0.02,
    threshold: float = 0.5,
    min_distance_sec: float = 0.25,
) -> Tuple[np.ndarray, List[float]]:
    """Extract Speaker Change Detection (SCD) probabilities and local-peak timestamps."""
    probs = _sigmoid_np(scd_scores) if is_logits else np.clip(
        np.asarray(scd_scores, dtype=np.float32), 0.0, 1.0
    )
    curve = probs if probs.ndim == 1 else probs[0]
    n = curve.shape[0]
    if n == 0:
        return probs, []

    min_dist_frames = max(1, int(round(min_distance_sec / frame_duration_sec)))
    # Local maxima above threshold
    candidates: List[Tuple[float, int]] = []
    for i in range(n):
        val = float(curve[i])
        if val < threshold:
            continue
        left_ok = (i == 0) or (val >= float(curve[i - 1]))
        right_ok = (i == n - 1) or (val > float(curve[i + 1]))
        if left_ok and right_ok:
            candidates.append((val, i))

    # Greedy NMS by peak height with minimum distance spacing
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    selected: List[int] = []
    for _, idx in candidates:
        if all(abs(idx - s) >= min_dist_frames for s in selected):
            selected.append(idx)
    selected.sort()
    timestamps = [round(idx * frame_duration_sec, 4) for idx in selected]
    return probs, timestamps


def derive_scd_targets_from_powerset(
    powerset_labels: np.ndarray,
    *,
    dilation_frames: int = 5,
    mode: str = "gaussian",
    sigma: float = 2.0,
) -> np.ndarray:
    """Derive dilated frame-level SCD targets `(..., T)` in `[0, 1]` from powerset labels."""
    labels = np.asarray(powerset_labels, dtype=np.int32)
    squeeze = labels.ndim == 1
    if squeeze:
        labels = labels[None, :]
    bsz, t_len = labels.shape
    raw = np.zeros((bsz, t_len), dtype=np.float32)
    if t_len > 1:
        raw[:, 1:] = (labels[:, 1:] != labels[:, :-1]).astype(np.float32)

    if dilation_frames <= 0:
        return raw[0] if squeeze else raw

    offsets = np.arange(-dilation_frames, dilation_frames + 1, dtype=np.float32)
    if mode == "gaussian":
        kernel = np.exp(-0.5 * (offsets / max(float(sigma), 1e-3)) ** 2).astype(np.float32)
    elif mode == "window":
        kernel = np.ones_like(offsets, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported SCD dilation mode={mode!r}")

    out = np.zeros_like(raw)
    for shift, weight in zip(range(-dilation_frames, dilation_frames + 1), kernel):
        if shift == 0:
            shifted = raw
        elif shift > 0:
            shifted = np.pad(raw[:, :-shift], ((0, 0), (shift, 0)), mode="constant")
        else:
            s = -shift
            shifted = np.pad(raw[:, s:], ((0, 0), (0, s)), mode="constant")
        out = np.maximum(out, shifted * float(weight))

    return out[0] if squeeze else out


def segment_audio(
    predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    chunk_duration_sec: float = 10.0,
    step_duration_sec: float = 1.0,
    batch_size: int = 8,
    window: str = "hann",
    vad_onset: float = 0.5,
    vad_offset: float = 0.5,
    osd_onset: float = 0.5,
    osd_offset: float = 0.5,
    scd_threshold: float = 0.5,
    scd_min_distance_sec: float = 0.25,
    speaker_threshold: float = 0.5,
) -> SegmentationResult:
    """Run sliding-window segmentation & stitching over an arbitrary-length recording.

    Args:
      predict_fn: Callable taking `(B, T_wav)` float32 waveforms and returning
        `(powerset_log_probs (B, T_frames, 7), scd_logits (B, T_frames))`.
      waveform: 1D float32 audio at `sample_rate` (default 16 kHz).
    """
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    duration_sec = float(wav.shape[0]) / float(sample_rate)
    frame_stride = 320
    frame_dt = float(frame_stride) / float(sample_rate)  # 0.02s (50 Hz)

    chunk_samples = max(frame_stride, int(round(chunk_duration_sec * sample_rate)))
    chunk_samples = (chunk_samples // frame_stride) * frame_stride
    step_samples = max(frame_stride, int(round(step_duration_sec * sample_rate)))
    step_samples = (step_samples // frame_stride) * frame_stride

    if wav.shape[0] <= chunk_samples:
        start_samples = [0]
    else:
        start_samples = list(range(0, wav.shape[0] - chunk_samples + 1, step_samples))
        if start_samples[-1] + chunk_samples < wav.shape[0]:
            start_samples.append(wav.shape[0] - chunk_samples)

    chunks: List[np.ndarray] = []
    for s in start_samples:
        seg = wav[s : s + chunk_samples]
        if seg.shape[0] < chunk_samples:
            seg = np.pad(seg, (0, chunk_samples - seg.shape[0]), mode="constant")
        chunks.append(seg)

    all_ps_probs: List[np.ndarray] = []
    all_scd_probs: List[np.ndarray] = []
    for i in range(0, len(chunks), max(1, int(batch_size))):
        batch_wav = np.stack(chunks[i : i + batch_size], axis=0).astype(np.float32)
        ps_lp, scd_lg = predict_fn(batch_wav)
        all_ps_probs.append(powerset_to_probs(ps_lp, is_log_probs=True))
        all_scd_probs.append(_sigmoid_np(scd_lg))

    chunk_ps = np.concatenate(all_ps_probs, axis=0)  # (N, T_c, 7)
    chunk_ml = np.matmul(chunk_ps, POWERSET_MAPPING).astype(np.float32)  # (N, T_c, 3)
    chunk_scd = np.concatenate(all_scd_probs, axis=0).astype(np.float32)  # (N, T_c)
    chunk_starts = np.asarray(
        [float(s) / float(sample_rate) for s in start_samples], dtype=np.float32
    )

    n_chunks, t_chunk, _ = chunk_ps.shape
    total_frames = max(1, int(math.ceil(max(duration_sec, frame_dt) / frame_dt)))

    if window == "hann" and t_chunk > 2:
        w_chunk = np.maximum(
            np.hanning(t_chunk + 2)[1:-1].astype(np.float32), 0.1
        )
    else:
        w_chunk = np.ones((t_chunk,), dtype=np.float32)

    vad_num = np.zeros((total_frames,), dtype=np.float32)
    osd_num = np.zeros((total_frames,), dtype=np.float32)
    scd_num = np.zeros((total_frames,), dtype=np.float32)
    ml_num = np.zeros((total_frames, 3), dtype=np.float32)
    den = np.zeros((total_frames,), dtype=np.float32)

    for ci in range(n_chunks):
        f0 = int(round(float(chunk_starts[ci]) / frame_dt))
        f1 = min(total_frames, f0 + t_chunk)
        ln = f1 - f0
        if ln <= 0:
            continue
        w = w_chunk[:ln]
        ps_c = chunk_ps[ci, :ln]
        ml_c = chunk_ml[ci, :ln]
        scd_c = chunk_scd[ci, :ln]

        # Align local speaker slots to running global curves via Hungarian overlap matching
        if ci > 0 and np.any(den[f0:f1] > 0):
            valid = den[f0:f1] > 0
            ref = ml_num[f0:f1][valid] / np.maximum(den[f0:f1][valid, None], 1e-6)
            cur = ml_c[valid]
            # Cost matrix: negative inner product across overlapping frames
            sim = cur.T @ ref  # (3, 3): sim[local_slot, global_slot]
            row_ind, col_ind = linear_sum_assignment(-sim)
            aligned_ml = np.zeros_like(ml_c)
            for r, c in zip(row_ind, col_ind):
                aligned_ml[:, c] = ml_c[:, r]
        else:
            aligned_ml = ml_c

        vad_num[f0:f1] += w * (1.0 - ps_c[:, 0])
        osd_num[f0:f1] += w * np.sum(ps_c[:, 4:7], axis=-1)
        scd_num[f0:f1] += w * scd_c
        ml_num[f0:f1] += w[:, None] * aligned_ml
        den[f0:f1] += w

    safe_den = np.maximum(den, 1e-6)
    vad_probs = np.clip(vad_num / safe_den, 0.0, 1.0).astype(np.float32)
    osd_probs = np.clip(osd_num / safe_den, 0.0, 1.0).astype(np.float32)
    scd_probs = np.clip(scd_num / safe_den, 0.0, 1.0).astype(np.float32)
    ml_probs = np.clip(ml_num / safe_den[:, None], 0.0, 1.0).astype(np.float32)

    vad_segs = binarize_curve(
        vad_probs,
        frame_duration_sec=frame_dt,
        onset=vad_onset,
        offset=vad_offset,
        min_duration_on=0.05,
        min_duration_off=0.05,
        label="SPEECH",
    )
    osd_segs = binarize_curve(
        osd_probs,
        frame_duration_sec=frame_dt,
        onset=osd_onset,
        offset=osd_offset,
        min_duration_on=0.05,
        min_duration_off=0.05,
        label="OVERLAP",
    )
    _, scd_ts = extract_scd(
        scd_probs,
        is_logits=False,
        frame_duration_sec=frame_dt,
        threshold=scd_threshold,
        min_distance_sec=scd_min_distance_sec,
    )

    spk_segs: List[Segment] = []
    for spk_idx in range(3):
        spk_segs.extend(
            binarize_curve(
                ml_probs[:, spk_idx],
                frame_duration_sec=frame_dt,
                onset=speaker_threshold,
                offset=speaker_threshold,
                min_duration_on=0.05,
                min_duration_off=0.05,
                label=f"SPEAKER_{spk_idx:02d}",
            )
        )
    spk_segs.sort(key=lambda seg: (seg.start, seg.end, seg.label))

    return SegmentationResult(
        duration_sec=duration_sec,
        frame_duration_sec=frame_dt,
        chunk_duration_sec=float(chunk_samples) / float(sample_rate),
        step_duration_sec=float(step_samples) / float(sample_rate),
        chunk_starts=chunk_starts,
        chunk_powerset_probs=chunk_ps,
        chunk_multilabel_probs=chunk_ml,
        chunk_scd_probs=chunk_scd,
        multilabel_probs=ml_probs,
        vad_probs=vad_probs,
        osd_probs=osd_probs,
        scd_probs=scd_probs,
        vad_segments=vad_segs,
        osd_segments=osd_segs,
        speaker_segments=spk_segs,
        scd_timestamps=scd_ts,
    )


def to_rttm(segments: Sequence[Segment], uri: str = "recording") -> str:
    """Serialize `Segment` objects into standard NIST RTTM format."""
    lines: List[str] = []
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.label)):
        if seg.duration <= 0.0:
            continue
        lines.append(
            f"SPEAKER {uri} 1 {seg.start:.3f} {seg.duration:.3f} "
            f"<NA> <NA> {seg.label} <NA> <NA>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def to_pyannote_compatible_curves(
    result: SegmentationResult,
) -> Dict[str, Any]:
    """Export curves in a drop-in dictionary format for WhisperX / diarizers / pyannote."""
    return {
        "chunk_powerset_probs": result.chunk_powerset_probs,
        "chunk_multilabel_probs": result.chunk_multilabel_probs,
        "chunk_starts": result.chunk_starts,
        "chunk_duration": float(result.chunk_duration_sec),
        "frame_duration": float(result.frame_duration_sec),
        "frame_rate": float(round(1.0 / result.frame_duration_sec, 4)),
        "multilabel_probs": result.multilabel_probs,
        "vad_probs": result.vad_probs,
        "osd_probs": result.osd_probs,
        "scd_probs": result.scd_probs,
        "sliding_window": {
            "start": 0.0,
            "duration": float(result.chunk_duration_sec),
            "step": float(result.step_duration_sec),
        },
    }
