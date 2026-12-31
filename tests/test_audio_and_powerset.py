"""Audio frontend cross-framework parity, powerset decoding, stitching, and metrics tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import torch

from flaxsegment.audio import (
    compute_log_mel_fbank_numpy,
    compute_whisper_log_mel_numpy,
)
from flaxsegment.metrics import (
    compute_powerset_accuracy,
    evaluate_segmentation_batch,
)
from flaxsegment.models.layers import (
    DifferentiableLogMelFbank,
    WhisperLogMelFbank,
)
from flaxsegment.powerset import (
    POWERSET_PERMUTATION_TABLE,
    derive_scd_targets_from_powerset,
    extract_osd,
    extract_scd,
    extract_vad,
    multilabel_to_powerset,
    powerset_to_multilabel,
    segment_audio,
    to_pyannote_compatible_curves,
    to_rttm,
)
from flaxsegment.torch_models import (
    TorchLogMelFbank,
    TorchWhisperLogMelFbank,
)


def test_log_mel_fbank_numpy_jax_torch_parity() -> None:
    rng = np.random.default_rng(7)
    wav = rng.normal(0.0, 0.2, size=(2, 16000)).astype(np.float32)

    for causal in (False, True):
        np_fb, _ = compute_log_mel_fbank_numpy(wav, causal=causal)
        jax_mod = DifferentiableLogMelFbank(causal=causal)
        jax_fb, _ = jax_mod.apply({}, jnp.asarray(wav))
        jax_fb_np = np.asarray(jax_fb, dtype=np.float32)

        pt_mod = TorchLogMelFbank(causal=causal).eval()
        with torch.no_grad():
            pt_fb, _ = pt_mod(torch.from_numpy(wav))
        pt_fb_np = pt_fb.numpy()

        assert np_fb.shape == (2, 100, 80)
        assert np.max(np.abs(np_fb - jax_fb_np)) < 1e-4
        assert np.max(np.abs(np_fb - pt_fb_np)) < 1e-4
        assert np.max(np.abs(jax_fb_np - pt_fb_np)) < 1e-4


def test_whisper_log_mel_numpy_jax_torch_parity() -> None:
    rng = np.random.default_rng(11)
    wav = rng.normal(0.0, 0.2, size=(2, 16000)).astype(np.float32)

    np_mel = compute_whisper_log_mel_numpy(wav)
    jax_mel = np.asarray(
        WhisperLogMelFbank().apply({}, jnp.asarray(wav)), dtype=np.float32
    )
    with torch.no_grad():
        pt_mel = TorchWhisperLogMelFbank()(torch.from_numpy(wav)).numpy()

    assert np_mel.shape == (2, 100, 80)
    assert np.max(np.abs(np_mel - jax_mel)) < 1e-4
    assert np.max(np.abs(np_mel - pt_mel)) < 1e-4
    assert np.max(np.abs(jax_mel - pt_mel)) < 1e-4


def test_powerset_helpers_vad_osd_scd_and_stitching() -> None:
    # Build a clean 500-frame (10s) ground-truth powerset sequence
    labels = np.zeros((500,), dtype=np.int32)
    labels[50:150] = 1  # spk 0: 1.0s - 3.0s
    labels[150:220] = 4  # spk 0+1 overlap: 3.0s - 4.4s
    labels[220:350] = 2  # spk 1: 4.4s - 7.0s
    labels[380:460] = 3  # spk 2: 7.6s - 9.2s

    # Sharp synthetic log-probs matching labels
    logits = np.full((500, 7), -12.0, dtype=np.float32)
    logits[np.arange(500), labels] = 0.0
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))

    ml_soft = powerset_to_multilabel(log_probs, is_log_probs=True, soft=True)
    ml_hard = powerset_to_multilabel(log_probs, is_log_probs=True, soft=False)
    assert ml_soft.shape == (500, 3)
    assert np.array_equal(multilabel_to_powerset(ml_hard), labels)

    vad_probs, vad_segs = extract_vad(log_probs, is_log_probs=True)
    assert vad_probs.shape == (500,)
    assert len(vad_segs) == 2  # [1.0, 7.0] and [7.6, 9.2]

    osd_probs, osd_segs = extract_osd(log_probs, is_log_probs=True)
    assert osd_probs.shape == (500,)
    assert len(osd_segs) == 1
    assert abs(osd_segs[0].start - 3.0) < 0.05
    assert abs(osd_segs[0].end - 4.4) < 0.05

    scd_tgt = derive_scd_targets_from_powerset(labels, dilation_frames=5, mode="gaussian")
    scd_logits = np.where(scd_tgt > 0.5, 6.0, -6.0).astype(np.float32)
    scd_probs, scd_ts = extract_scd(scd_logits, is_logits=True, threshold=0.5)
    assert scd_probs.shape == (500,)
    assert len(scd_ts) >= 4

    # Evaluation metrics: exact match AND permutation invariance
    metrics = evaluate_segmentation_batch(
        log_probs[None, ...], scd_logits[None, ...], labels[None, ...]
    )
    assert metrics["powerset_acc"] == 1.0
    assert metrics["powerset_pit_acc"] == 1.0
    assert metrics["vad_f1"] == 1.0
    assert metrics["osd_f1"] == 1.0
    assert metrics["scd_f1_250ms"] == 1.0

    # Permute target speaker slots with a 3-cycle -> canonical acc drops, PIT acc remains 1.0
    perm_labels = POWERSET_PERMUTATION_TABLE[3][labels]
    assert compute_powerset_accuracy(log_probs, perm_labels, pit=False) < 0.5
    assert compute_powerset_accuracy(log_probs, perm_labels, pit=True) == 1.0

    # Sliding-window stitching over a 25-second recording
    sr = 16000
    long_wav = np.zeros((25 * sr,), dtype=np.float32)

    def _mock_predict(batch_wav: np.ndarray):
        bsz, n_samp = batch_wav.shape
        t_f = n_samp // 320
        ps = np.full((bsz, t_f, 7), -10.0, dtype=np.float32)
        ps[:, :, 1] = 0.0
        ps = ps - np.log(np.sum(np.exp(ps), axis=-1, keepdims=True))
        scd = np.full((bsz, t_f), -6.0, dtype=np.float32)
        scd[:, t_f // 2] = 6.0
        return ps, scd

    res = segment_audio(_mock_predict, long_wav, chunk_duration_sec=10.0, step_duration_sec=5.0)
    assert res.chunk_starts.shape[0] == 4
    assert res.multilabel_probs.shape == (1250, 3)
    assert res.vad_probs.shape == (1250,)
    assert res.osd_probs.shape == (1250,)
    assert res.scd_probs.shape == (1250,)

    rttm = to_rttm(res.speaker_segments, uri="meeting_01")
    assert "SPEAKER meeting_01 1 " in rttm

    curves = to_pyannote_compatible_curves(res)
    assert curves["frame_rate"] == 50.0
    assert curves["chunk_multilabel_probs"].shape == (4, 500, 3)
    assert curves["multilabel_probs"].shape == (1250, 3)
    assert jax.devices() is not None
