"""Exact streaming vs. offline parity and strict causality tests for `fbank_conformer_causal`."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flaxsegment.configs import preset_config
from flaxsegment.export import export_to_onnx
from flaxsegment.models import build_flax_model, init_streaming_cache
from flaxsegment.onnx_runtime import ONNXSegmenter
from flaxsegment.torch_models import TorchSegmenter


@pytest.mark.parametrize("chunk_frames", [1, 5, 25])
def test_causal_conformer_streaming_vs_offline_jax_torch_onnx(
    chunk_frames: int, tmp_path: Path
) -> None:
    cfg = preset_config("fbank_conformer_causal")
    # Use a shorter sliding window in unit test to exercise ring-buffer wraparound too!
    cfg.model.max_cache_frames = 30
    flax_model = build_flax_model(cfg)

    total_frames = 75  # 1.5s = 24,000 samples (> max_cache_frames=30 to test eviction!)
    total_samples = total_frames * 320
    chunk_samples = chunk_frames * 320

    rng = np.random.default_rng(42 + chunk_frames)
    wav = rng.normal(0.0, 0.2, size=(1, total_samples)).astype(np.float32)
    params = flax_model.init(
        jax.random.PRNGKey(0), jnp.asarray(wav[:, :1600]), deterministic=True
    )["params"]

    # 1. JAX Offline vs JAX Streaming
    jax_off, _ = flax_model.apply(
        {"params": params}, jnp.asarray(wav), cache=None, deterministic=True
    )
    off_ps = np.asarray(jax_off["powerset_log_probs"], dtype=np.float32)
    off_scd = np.asarray(jax_off["scd_logits"], dtype=np.float32)

    cache = init_streaming_cache(cfg, batch_size=1)
    stream_ps_list = []
    stream_scd_list = []
    for start in range(0, total_samples, chunk_samples):
        chunk = wav[:, start : start + chunk_samples]
        out_c, cache = flax_model.apply(
            {"params": params}, jnp.asarray(chunk), cache=cache, deterministic=True
        )
        stream_ps_list.append(np.asarray(out_c["powerset_log_probs"], dtype=np.float32))
        stream_scd_list.append(np.asarray(out_c["scd_logits"], dtype=np.float32))
    jax_stream_ps = np.concatenate(stream_ps_list, axis=1)
    jax_stream_scd = np.concatenate(stream_scd_list, axis=1)

    assert np.max(np.abs(off_ps - jax_stream_ps)) < 1e-4
    assert np.max(np.abs(off_scd - jax_stream_scd)) < 1e-4

    # 2. Export stateful ONNX + safetensors and test PyTorch & ONNX streaming parity!
    export_dir = tmp_path / f"causal_{chunk_frames}"
    export_to_onnx(
        cfg,
        params,
        export_dir,
        export_int8=False,
        backend="torch",
        sample_wav_len=1600,
        verify_wav_len=total_samples,
    )

    t_seg = TorchSegmenter.from_pretrained(export_dir, device="cpu")
    t_cache = t_seg.init_stream_state(batch_size=1)
    t_ps_chunks, t_scd_chunks = [], []
    for start in range(0, total_samples, chunk_samples):
        ps_c, scd_c, t_cache = t_seg.predict_chunk(
            wav[:, start : start + chunk_samples], cache=t_cache
        )
        t_ps_chunks.append(ps_c)
        t_scd_chunks.append(scd_c)
    t_stream_ps = np.concatenate(t_ps_chunks, axis=1)
    t_stream_scd = np.concatenate(t_scd_chunks, axis=1)
    assert np.max(np.abs(off_ps - t_stream_ps)) < 1e-4
    assert np.max(np.abs(off_scd - t_stream_scd)) < 1e-4

    o_seg = ONNXSegmenter.from_pretrained(export_dir, quantized=False)
    assert o_seg.is_stateful
    o_state = o_seg.init_stream_state(batch_size=1)
    o_ps_chunks, o_scd_chunks = [], []
    for start in range(0, total_samples, chunk_samples):
        ps_c, scd_c, o_state = o_seg.predict_chunk(
            wav[:, start : start + chunk_samples], state=o_state
        )
        o_ps_chunks.append(ps_c)
        o_scd_chunks.append(scd_c)
    o_stream_ps = np.concatenate(o_ps_chunks, axis=1)
    o_stream_scd = np.concatenate(o_scd_chunks, axis=1)
    assert np.max(np.abs(off_ps - o_stream_ps)) < 1e-4
    assert np.max(np.abs(off_scd - o_stream_scd)) < 1e-4


def test_causal_conformer_strict_zero_future_leakage() -> None:
    cfg = preset_config("fbank_conformer_causal")
    model = build_flax_model(cfg)
    rng = np.random.default_rng(77)
    wav1 = rng.normal(0.0, 0.2, size=(1, 16000)).astype(np.float32)  # 50 frames
    wav2 = wav1.copy()
    cut_frame = 25
    wav2[:, cut_frame * 320 :] = rng.normal(0.0, 0.5, size=(1, 16000 - cut_frame * 320))

    params = model.init(
        jax.random.PRNGKey(0), jnp.asarray(wav1), deterministic=True
    )["params"]
    o1, _ = model.apply({"params": params}, jnp.asarray(wav1), deterministic=True)
    o2, _ = model.apply({"params": params}, jnp.asarray(wav2), deterministic=True)

    diff_past = np.max(
        np.abs(
            np.asarray(o1["powerset_log_probs"])[:, :cut_frame, :]
            - np.asarray(o2["powerset_log_probs"])[:, :cut_frame, :]
        )
    )
    diff_future = np.max(
        np.abs(
            np.asarray(o1["powerset_log_probs"])[:, cut_frame:, :]
            - np.asarray(o2["powerset_log_probs"])[:, cut_frame:, :]
        )
    )
    assert diff_past < 1e-6, f"Future audio leaked into past frames: diff={diff_past}"
    assert diff_future > 1e-3
