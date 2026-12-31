"""All 6 architectures: shapes, parameter counts, JAX<->PyTorch<->ONNX parity (<1e-4)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

from flaxsegment.configs import SUPPORTED_ARCHITECTURES, preset_config
from flaxsegment.export import export_to_onnx
from flaxsegment.models import (
    build_flax_model,
    count_parameters,
    load_whisper_encoder_weights_into_flax,
)
from flaxsegment.onnx_runtime import ONNXSegmenter
from flaxsegment.torch_models import TorchSegmenter

# Expected parameter count bounds for each of the 6 architectures
EXPECTED_PARAM_BOUNDS = {
    "sincnet_bilstm": (1_100_000, 2_000_000),
    "fbank_conformer_small": (2_800_000, 4_500_000),
    "fbank_conformer_base": (8_000_000, 11_000_000),
    "fbank_conformer_causal": (3_200_000, 5_000_000),
    "eres2_conformer_seg": (5_500_000, 8_000_000),
    "whisper_enc_powerset": (8_000_000, 12_000_000),
}


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_all_architectures_contract_and_jax_torch_onnx_parity(
    arch: str, tmp_path: Path
) -> None:
    cfg = preset_config(arch)
    flax_model = build_flax_model(cfg)

    rng = np.random.default_rng(123)
    # 1. Verify exact 50 Hz contract on a 10.0s chunk (160,000 samples -> 500 frames)
    wav_10s = rng.normal(0.0, 0.15, size=(1, 160000)).astype(np.float32)
    params = flax_model.init(
        jax.random.PRNGKey(0), jnp.asarray(wav_10s[:, :16000]), deterministic=True
    )["params"]

    n_params = count_parameters(params)
    lo, hi = EXPECTED_PARAM_BOUNDS[arch]
    assert lo <= n_params <= hi, (
        f"{arch}: num_params={n_params:,} outside expected [{lo:,}, {hi:,}]"
    )

    outs_10s, _ = flax_model.apply(
        {"params": params}, jnp.asarray(wav_10s), deterministic=True
    )
    ps_10s = np.asarray(outs_10s["powerset_log_probs"], dtype=np.float32)
    scd_10s = np.asarray(outs_10s["scd_logits"], dtype=np.float32)
    assert ps_10s.shape == (1, 500, 7)
    assert scd_10s.shape == (1, 500)
    # Verify normalized log-probabilities
    prob_sum = np.sum(np.exp(ps_10s), axis=-1)
    assert np.max(np.abs(prob_sum - 1.0)) < 1e-4

    # 2. Export to PyTorch safetensors + dynamic-length ONNX FP32 & INT8
    #    and verify parity on a different dynamic length (25,600 samples = 80 frames)
    export_dir = tmp_path / arch
    report = export_to_onnx(
        cfg,
        params,
        export_dir,
        export_int8=True,
        backend="torch",
        sample_wav_len=16000,
        verify_wav_len=25600,
    )

    assert report.jax_vs_torch_powerset_max_abs_diff is not None
    assert report.jax_vs_torch_scd_max_abs_diff is not None
    assert report.jax_vs_onnx_fp32_powerset_max_abs_diff is not None
    assert report.jax_vs_onnx_fp32_scd_max_abs_diff is not None

    assert report.jax_vs_torch_powerset_max_abs_diff < 1e-4, (
        f"{arch} JAX vs PyTorch powerset diff={report.jax_vs_torch_powerset_max_abs_diff}"
    )
    assert report.jax_vs_torch_scd_max_abs_diff < 1e-4, (
        f"{arch} JAX vs PyTorch SCD diff={report.jax_vs_torch_scd_max_abs_diff}"
    )
    assert report.jax_vs_onnx_fp32_powerset_max_abs_diff < 1e-4, (
        f"{arch} JAX vs ONNX FP32 powerset diff={report.jax_vs_onnx_fp32_powerset_max_abs_diff}"
    )
    assert report.jax_vs_onnx_fp32_scd_max_abs_diff < 1e-4, (
        f"{arch} JAX vs ONNX FP32 SCD diff={report.jax_vs_onnx_fp32_scd_max_abs_diff}"
    )

    # 3. Verify reloaded TorchSegmenter and ONNXSegmenter on dynamic length (9,600 -> 30 frames)
    wav_dyn = rng.normal(0.0, 0.15, size=(1, 9600)).astype(np.float32)
    t_seg = TorchSegmenter.from_pretrained(export_dir, device="cpu")
    o_seg = ONNXSegmenter.from_pretrained(export_dir, quantized=False)
    o_int8 = ONNXSegmenter.from_pretrained(export_dir, quantized=True)

    t_ps, t_scd, _ = t_seg.predict_chunk(wav_dyn)
    o_ps, o_scd, _ = o_seg.predict_chunk(wav_dyn)
    o8_ps, o8_scd, _ = o_int8.predict_chunk(wav_dyn)

    assert t_ps.shape == (1, 30, 7)
    assert o_ps.shape == (1, 30, 7)
    assert o8_ps.shape == (1, 30, 7)
    assert t_scd.shape == (1, 30)
    assert o_scd.shape == (1, 30)
    assert o8_scd.shape == (1, 30)
    assert np.max(np.abs(t_ps - o_ps)) < 1e-4
    assert np.max(np.abs(t_scd - o_scd)) < 1e-4


def test_whisper_encoder_safetensors_loader(tmp_path: Path) -> None:
    cfg = preset_config("whisper_enc_powerset")
    model = build_flax_model(cfg)
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((1, 16000), dtype=jnp.float32), deterministic=True
    )["params"]

    # Create a deterministic synthetic HF Whisper safetensors file matching whisper-tiny schema
    d = cfg.model.whisper_d_model
    ffn = cfg.model.whisper_encoder_ffn_dim
    rng = np.random.default_rng(99)
    tensors = {
        "model.encoder.conv1.weight": rng.normal(0, 0.02, (d, 80, 3)).astype(np.float32),
        "model.encoder.conv1.bias": rng.normal(0, 0.02, (d,)).astype(np.float32),
        "model.encoder.conv2.weight": rng.normal(0, 0.02, (d, d, 3)).astype(np.float32),
        "model.encoder.conv2.bias": rng.normal(0, 0.02, (d,)).astype(np.float32),
        "model.encoder.embed_positions.weight": rng.normal(
            0, 0.02, (cfg.model.whisper_max_source_positions, d)
        ).astype(np.float32),
        "model.encoder.layer_norm.weight": np.ones((d,), dtype=np.float32),
        "model.encoder.layer_norm.bias": np.zeros((d,), dtype=np.float32),
    }
    for idx in range(cfg.model.whisper_encoder_layers):
        p = f"model.encoder.layers.{idx}"
        tensors[f"{p}.self_attn_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
        tensors[f"{p}.self_attn_layer_norm.bias"] = np.zeros((d,), dtype=np.float32)
        tensors[f"{p}.final_layer_norm.weight"] = np.ones((d,), dtype=np.float32)
        tensors[f"{p}.final_layer_norm.bias"] = np.zeros((d,), dtype=np.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        tensors[f"{p}.self_attn.q_proj.bias"] = rng.normal(0, 0.02, (d,)).astype(np.float32)
        tensors[f"{p}.self_attn.k_proj.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        tensors[f"{p}.self_attn.v_proj.bias"] = rng.normal(0, 0.02, (d,)).astype(np.float32)
        tensors[f"{p}.self_attn.out_proj.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        tensors[f"{p}.self_attn.out_proj.bias"] = rng.normal(0, 0.02, (d,)).astype(np.float32)
        tensors[f"{p}.fc1.weight"] = rng.normal(0, 0.02, (ffn, d)).astype(np.float32)
        tensors[f"{p}.fc1.bias"] = rng.normal(0, 0.02, (ffn,)).astype(np.float32)
        tensors[f"{p}.fc2.weight"] = rng.normal(0, 0.02, (d, ffn)).astype(np.float32)
        tensors[f"{p}.fc2.bias"] = rng.normal(0, 0.02, (d,)).astype(np.float32)

    st_file = tmp_path / "model.safetensors"
    save_file(tensors, str(st_file))

    loaded_params, count = load_whisper_encoder_weights_into_flax(params, tmp_path)
    # 7 global + 4 layers * 15 tensors = 67 tensors
    assert count == 7 + 4 * 15
    assert np.allclose(
        np.asarray(loaded_params["whisper_encoder"]["embed_positions"]),
        tensors["model.encoder.embed_positions.weight"],
    )
    outs, _ = model.apply(
        {"params": loaded_params},
        jnp.ones((1, 16000), dtype=jnp.float32) * 0.05,
        deterministic=True,
    )
    assert np.all(np.isfinite(np.asarray(outs["powerset_log_probs"])))
