"""Deterministic export of FlaxSegment checkpoints to PyTorch safetensors & ONNX FP32/INT8.

Provides automated numerical parity verification across JAX Flax, standalone PyTorch,
and ONNX Runtime FP32 (plus INT8 quantization fidelity).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models import build_flax_model, init_streaming_cache
from flaxsegment.weights import save_flax_as_safetensors


@dataclass
class ExportReport:
    """Verified export artifacts and directly measured numerical parity metrics."""

    architecture: str
    causal: bool
    export_backend: str
    safetensors_path: Optional[str]
    onnx_fp32_path: Optional[str]
    onnx_int8_path: Optional[str]
    fp32_size_mb: Optional[float]
    int8_size_mb: Optional[float]
    jax_vs_torch_powerset_max_abs_diff: Optional[float]
    jax_vs_torch_scd_max_abs_diff: Optional[float]
    jax_vs_onnx_fp32_powerset_max_abs_diff: Optional[float]
    jax_vs_onnx_fp32_scd_max_abs_diff: Optional[float]
    jax_vs_onnx_int8_powerset_max_abs_diff: Optional[float]


def _flatten_torch_cache(
    cache: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[Any]]:
    """Deterministically flatten PyTorch causal streaming cache into `(names, tensors)`."""
    if cache is None:
        return [], []
    tensors: List[Any] = [cache["wav"], cache["sub"]["conv1"], cache["sub"]["conv2"]]
    blocks = cache["blocks"]
    for idx in range(len(blocks)):
        b = blocks[f"block_{idx}"]
        tensors.extend(
            [b["attn"]["k"], b["attn"]["v"], b["attn"]["valid_len"], b["conv"]]
        )
    names = [f"state_in_{i:02d}" for i in range(len(tensors))]
    return names, tensors


def _unflatten_torch_cache(
    tensors: List[Any],
    num_layers: int,
) -> Dict[str, Any]:
    """Reconstruct PyTorch causal streaming cache from flattened state tensors."""
    idx = 0
    wav = tensors[idx]
    idx += 1
    c1 = tensors[idx]
    idx += 1
    c2 = tensors[idx]
    idx += 1
    blocks: Dict[str, Any] = {}
    for layer_idx in range(num_layers):
        k = tensors[idx]
        v = tensors[idx + 1]
        vl = tensors[idx + 2]
        cv = tensors[idx + 3]
        idx += 4
        blocks[f"block_{layer_idx}"] = {
            "attn": {"k": k, "v": v, "valid_len": vl},
            "conv": cv,
        }
    return {"wav": wav, "sub": {"conv1": c1, "conv2": c2}, "blocks": blocks}


def _export_via_torch(
    cfg: FlaxSegmentConfig,
    st_path: Path,
    fp32_path: Path,
    *,
    opset: int = 17,
    sample_wav_len: int = 16000,
) -> None:
    """Export standalone PyTorch mirror loaded from `st_path` to dynamic-length ONNX."""
    import torch
    import torch.nn as nn

    from flaxsegment.torch_models import (
        TorchSegmenter,
        init_torch_streaming_cache,
    )

    seg = TorchSegmenter.from_pretrained(st_path.parent, device="cpu")
    model = seg.model
    model.eval()

    dummy_wav = torch.zeros((1, sample_wav_len), dtype=torch.float32)

    if cfg.model.causal:
        init_cache = init_torch_streaming_cache(cfg, batch_size=1, device="cpu")
        state_in_names, state_in_tensors = _flatten_torch_cache(init_cache)
        state_out_names = [f"state_out_{i:02d}" for i in range(len(state_in_names))]
        num_layers = cfg.model.num_layers

        class _StatefulWrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, waveform: torch.Tensor, *states: torch.Tensor):
                cache_in = _unflatten_torch_cache(list(states), num_layers=num_layers)
                outs, next_cache = self.inner(waveform, cache=cache_in)
                _, out_tensors = _flatten_torch_cache(next_cache)
                return (outs["powerset_log_probs"], outs["scd_logits"], *out_tensors)

        wrapper = _StatefulWrapper(model).eval()
        input_names = ["waveform", *state_in_names]
        output_names = ["powerset_log_probs", "scd_logits", *state_out_names]
        dynamic_axes: Dict[str, Dict[int, str]] = {
            "waveform": {1: "T_wav"},
            "powerset_log_probs": {1: "T_frames"},
            "scd_logits": {1: "T_frames"},
        }
        torch.onnx.export(
            wrapper,
            (dummy_wav, *state_in_tensors),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
    else:
        class _OfflineWrapper(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, waveform: torch.Tensor):
                outs, _ = self.inner(waveform, cache=None)
                return outs["powerset_log_probs"], outs["scd_logits"]

        wrapper = _OfflineWrapper(model).eval()
        dynamic_axes = {
            "waveform": {0: "B", 1: "T_wav"},
            "powerset_log_probs": {0: "B", 1: "T_frames"},
            "scd_logits": {0: "B", 1: "T_frames"},
        }
        torch.onnx.export(
            wrapper,
            (dummy_wav,),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["waveform"],
            output_names=["powerset_log_probs", "scd_logits"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )


def _export_via_jax2tf(
    cfg: FlaxSegmentConfig,
    params: Any,
    fp32_path: Path,
    *,
    opset: int = 17,
) -> None:
    """Export Flax model directly to dynamic-length ONNX via `jax2tf` + `tf2onnx`."""
    from jax.experimental import jax2tf
    import tensorflow as tf
    import tf2onnx

    model = build_flax_model(cfg)
    init_cache = init_streaming_cache(cfg, batch_size=1) if cfg.model.causal else None
    if init_cache is not None:
        state_leaves, state_treedef = jax.tree_util.tree_flatten(init_cache)
        state_in_names = [f"state_in_{i:02d}" for i in range(len(state_leaves))]
    else:
        state_leaves, state_treedef, state_in_names = [], None, []

    def _jax_forward(*args):
        waveform = args[0]
        cache_in = None
        if state_treedef is not None:
            cache_in = jax.tree_util.tree_unflatten(state_treedef, list(args[1:]))
        outs, next_cache = model.apply(
            {"params": params},
            waveform,
            cache=cache_in,
            deterministic=True,
        )
        res = {
            "powerset_log_probs": outs["powerset_log_probs"],
            "scd_logits": outs["scd_logits"],
        }
        if state_treedef is not None and next_cache is not None:
            next_leaves, _ = jax.tree_util.tree_flatten(next_cache)
            for i, leaf in enumerate(next_leaves):
                res[f"state_out_{i:02d}"] = leaf
        return res

    poly_shapes: List[Optional[str]] = ["(1, T_wav)"]
    input_specs = [tf.TensorSpec(shape=(1, None), dtype=tf.float32, name="waveform")]
    for name, leaf in zip(state_in_names, state_leaves):
        tf_dtype = tf.int32 if leaf.dtype == jnp.int32 else tf.float32
        poly_shapes.append(None)
        input_specs.append(tf.TensorSpec(shape=tuple(leaf.shape), dtype=tf_dtype, name=name))

    tf_fn = jax2tf.convert(
        _jax_forward,
        polymorphic_shapes=poly_shapes,
        enable_xla=False,
    )
    tf_wrapped = tf.function(tf_fn, autograph=False)
    tf2onnx.convert.from_function(
        tf_wrapped,
        input_signature=input_specs,
        opset=opset,
        output_path=str(fp32_path),
    )


def export_to_onnx(
    cfg: FlaxSegmentConfig,
    params: Any,
    output_dir: Union[str, Path],
    *,
    export_int8: bool = True,
    backend: str = "auto",
    opset: int = 17,
    sample_wav_len: int = 16000,
    verify_wav_len: int = 25600,
) -> ExportReport:
    """Export Flax params to PyTorch `safetensors` + dynamic-length ONNX FP32 & INT8.

    Verifies numerical parity on a different dynamic waveform length (`verify_wav_len`)
    than the tracing length (`sample_wav_len`) to prove dynamic-length correctness!
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    st_path = save_flax_as_safetensors(cfg, params, out)

    chosen_backend = backend
    if chosen_backend == "auto":
        try:
            import torch  # noqa: F401

            chosen_backend = "torch"
        except ImportError:
            chosen_backend = "jax2tf"

    fp32_path = out / "model_fp32.onnx"
    if chosen_backend == "torch":
        _export_via_torch(cfg, st_path, fp32_path, opset=opset, sample_wav_len=sample_wav_len)
    elif chosen_backend == "jax2tf":
        _export_via_jax2tf(cfg, params, fp32_path, opset=opset)
    else:
        raise ValueError(f"Unsupported export backend={backend!r}; expected auto|torch|jax2tf")

    # Verify JAX vs PyTorch (if available) and JAX vs ONNX FP32 on a distinct dynamic length
    rng = np.random.default_rng(0)
    test_wav = rng.normal(0.0, 0.15, size=(1, verify_wav_len)).astype(np.float32)

    flax_model = build_flax_model(cfg)
    flax_cache = init_streaming_cache(cfg, batch_size=1) if cfg.model.causal else None
    jax_outs, _ = flax_model.apply(
        {"params": params},
        jnp.asarray(test_wav),
        cache=flax_cache,
        deterministic=True,
    )
    jax_ps = np.asarray(jax_outs["powerset_log_probs"], dtype=np.float32)
    jax_scd = np.asarray(jax_outs["scd_logits"], dtype=np.float32)

    torch_ps_diff: Optional[float] = None
    torch_scd_diff: Optional[float] = None
    try:
        from flaxsegment.torch_models import TorchSegmenter

        t_seg = TorchSegmenter.from_pretrained(out, device="cpu")
        t_ps, t_scd, _ = t_seg.predict_chunk(test_wav)
        torch_ps_diff = float(np.max(np.abs(jax_ps - t_ps)))
        torch_scd_diff = float(np.max(np.abs(jax_scd - t_scd)))
    except ImportError:
        pass

    from flaxsegment.onnx_runtime import ONNXSegmenter

    ort_fp32 = ONNXSegmenter(fp32_path, cfg)
    o_ps, o_scd, _ = ort_fp32.predict_chunk(test_wav)
    onnx_ps_diff = float(np.max(np.abs(jax_ps - o_ps)))
    onnx_scd_diff = float(np.max(np.abs(jax_scd - o_scd)))
    fp32_mb = round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3)

    int8_path_str: Optional[str] = None
    int8_mb: Optional[float] = None
    int8_ps_diff: Optional[float] = None
    if export_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out / "model_int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        ort_int8 = ONNXSegmenter(int8_path, cfg)
        o8_ps, _, _ = ort_int8.predict_chunk(test_wav)
        int8_path_str = str(int8_path)
        int8_mb = round(int8_path.stat().st_size / (1024.0 * 1024.0), 3)
        int8_ps_diff = float(np.max(np.abs(jax_ps - o8_ps)))

    report = ExportReport(
        architecture=cfg.model.architecture,
        causal=bool(cfg.model.causal),
        export_backend=chosen_backend,
        safetensors_path=str(st_path),
        onnx_fp32_path=str(fp32_path),
        onnx_int8_path=int8_path_str,
        fp32_size_mb=fp32_mb,
        int8_size_mb=int8_mb,
        jax_vs_torch_powerset_max_abs_diff=torch_ps_diff,
        jax_vs_torch_scd_max_abs_diff=torch_scd_diff,
        jax_vs_onnx_fp32_powerset_max_abs_diff=onnx_ps_diff,
        jax_vs_onnx_fp32_scd_max_abs_diff=onnx_scd_diff,
        jax_vs_onnx_int8_powerset_max_abs_diff=int8_ps_diff,
    )
    (out / "export_report.json").write_text(
        json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8"
    )
    return report
