"""Deterministic JAX/Flax <-> Pure-PyTorch `safetensors` weight converter.

Supports exact 1-to-1 conversion for all 6 FlaxSegment architectures:
  - `sincnet_bilstm`
  - `fbank_conformer_small`
  - `fbank_conformer_base`
  - `fbank_conformer_causal`
  - `eres2_conformer_seg`
  - `whisper_enc_powerset`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from flaxsegment.configs import FlaxSegmentConfig


def _np(arr: Any) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _convert_dense(src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str) -> None:
    out[f"{prefix}.weight"] = _np(src["kernel"]).T.copy()
    if "bias" in src:
        out[f"{prefix}.bias"] = _np(src["bias"]).copy()


def _convert_ln(src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str) -> None:
    out[f"{prefix}.weight"] = _np(src["scale"]).copy()
    out[f"{prefix}.bias"] = _np(src["bias"]).copy()


def _convert_conv1d(src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str) -> None:
    # Flax (K, C_in, C_out) -> PyTorch (C_out, C_in, K)
    out[f"{prefix}.weight"] = np.transpose(_np(src["kernel"]), (2, 1, 0)).copy()
    if "bias" in src:
        out[f"{prefix}.bias"] = _np(src["bias"]).copy()


def _convert_conv2d(src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str) -> None:
    # Flax (Kt, Kf, C_in, C_out) -> PyTorch (C_out, C_in, Kt, Kf)
    out[f"{prefix}.weight"] = np.transpose(_np(src["kernel"]), (3, 2, 0, 1)).copy()
    if "bias" in src:
        out[f"{prefix}.bias"] = _np(src["bias"]).copy()


def _convert_conformer_block(
    src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str
) -> None:
    for ffn_name in ("ffn1", "ffn2"):
        ffn = src[ffn_name]
        _convert_ln(ffn["ln"], out, f"{prefix}.{ffn_name}.ln")
        _convert_dense(ffn["fc1"], out, f"{prefix}.{ffn_name}.fc1")
        _convert_dense(ffn["fc2"], out, f"{prefix}.{ffn_name}.fc2")

    mhsa = src["mhsa"]
    _convert_ln(mhsa["ln"], out, f"{prefix}.mhsa.ln")
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        _convert_dense(mhsa[proj], out, f"{prefix}.mhsa.{proj}")

    conv = src["conv"]
    _convert_ln(conv["pre_ln"], out, f"{prefix}.conv.pre_ln")
    _convert_dense(conv["pw1"], out, f"{prefix}.conv.pw1")
    _convert_conv1d(conv["dw_conv"], out, f"{prefix}.conv.dw_conv")
    _convert_ln(conv["post_ln"], out, f"{prefix}.conv.post_ln")
    _convert_dense(conv["pw2"], out, f"{prefix}.conv.pw2")


def _convert_head(src: Dict[str, Any], out: Dict[str, np.ndarray], prefix: str = "head") -> None:
    _convert_ln(src["final_ln"], out, f"{prefix}.final_ln")
    _convert_dense(src["head_fc"], out, f"{prefix}.head_fc")
    _convert_dense(src["powerset_proj"], out, f"{prefix}.powerset_proj")
    _convert_dense(src["scd_proj"], out, f"{prefix}.scd_proj")


def _convert_lstm_cell_to_torch(
    cell: Dict[str, Any],
    out: Dict[str, np.ndarray],
    prefix: str,
    suffix: str = "",
) -> None:
    """Convert Flax `OptimizedLSTMCell` params (i, f, g, o) into PyTorch `nn.LSTM` weights."""
    gates = ("i", "f", "g", "o")
    w_ih = np.concatenate([_np(cell[f"i{g}"]["kernel"]).T for g in gates], axis=0)
    w_hh = np.concatenate([_np(cell[f"h{g}"]["kernel"]).T for g in gates], axis=0)
    b_hh = np.concatenate([_np(cell[f"h{g}"]["bias"]) for g in gates], axis=0)
    b_ih = np.zeros_like(b_hh)
    out[f"{prefix}.weight_ih_l0{suffix}"] = w_ih.copy()
    out[f"{prefix}.weight_hh_l0{suffix}"] = w_hh.copy()
    out[f"{prefix}.bias_ih_l0{suffix}"] = b_ih.copy()
    out[f"{prefix}.bias_hh_l0{suffix}"] = b_hh.copy()


def flax_params_to_torch_state_dict(
    cfg: FlaxSegmentConfig,
    params: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Convert a Flax `params` pytree to a NumPy dict matching PyTorch `state_dict()`."""
    arch = cfg.model.architecture
    mcfg = cfg.model
    out: Dict[str, np.ndarray] = {}

    if arch == "sincnet_bilstm":
        out["sinc_conv.low_hz"] = _np(params["sinc_conv"]["low_hz"]).copy()
        out["sinc_conv.band_hz"] = _np(params["sinc_conv"]["band_hz"]).copy()
        _convert_ln(params["sinc_ln0"], out, "sinc_ln0")
        _convert_conv1d(params["sinc_conv1"], out, "sinc_conv1")
        _convert_ln(params["sinc_ln1"], out, "sinc_ln1")
        _convert_conv1d(params["sinc_conv2"], out, "sinc_conv2")
        _convert_ln(params["sinc_ln2"], out, "sinc_ln2")

        for idx in range(mcfg.bilstm_num_layers):
            _convert_lstm_cell_to_torch(
                params[f"fwd_cell_{idx}"], out, f"bilstm_layers.{idx}", suffix=""
            )
            _convert_lstm_cell_to_torch(
                params[f"bwd_cell_{idx}"], out, f"bilstm_layers.{idx}", suffix="_reverse"
            )

        _convert_dense(params["mlp_fc1"], out, "mlp_fc1")
        _convert_dense(params["mlp_fc2"], out, "mlp_fc2")
        _convert_dense(params["powerset_proj"], out, "powerset_proj")
        _convert_dense(params["scd_proj"], out, "scd_proj")
        return out

    if arch in ("fbank_conformer_small", "fbank_conformer_base", "fbank_conformer_causal"):
        sub = params["subsampling"]
        _convert_conv2d(sub["conv1"], out, "subsampling.conv1")
        _convert_ln(sub["ln1"], out, "subsampling.ln1")
        _convert_conv2d(sub["conv2"], out, "subsampling.conv2")
        _convert_ln(sub["ln2"], out, "subsampling.ln2")
        _convert_dense(sub["out_proj"], out, "subsampling.out_proj")
        _convert_ln(sub["out_ln"], out, "subsampling.out_ln")

        for idx in range(mcfg.num_layers):
            _convert_conformer_block(params[f"conformer_{idx}"], out, f"blocks.{idx}")
        _convert_head(params["head"], out, "head")
        return out

    if arch == "eres2_conformer_seg":
        _convert_conv2d(params["stem_conv"], out, "stem_conv")
        _convert_ln(params["stem_ln"], out, "stem_ln")
        for s_idx, n_blk in enumerate(mcfg.eres2_num_blocks):
            for b_idx in range(n_blk):
                blk = params[f"stage{s_idx}_block{b_idx}"]
                pfx = f"stages.{s_idx}.{b_idx}"
                _convert_conv2d(blk["conv1"], out, f"{pfx}.conv1")
                _convert_ln(blk["ln1"], out, f"{pfx}.ln1")
                for sc in range(1, mcfg.eres2_scale):
                    _convert_conv2d(blk[f"res2_conv_{sc}"], out, f"{pfx}.res2_convs.{sc - 1}")
                    _convert_ln(blk[f"res2_ln_{sc}"], out, f"{pfx}.res2_lns.{sc - 1}")
                _convert_conv2d(blk["conv3"], out, f"{pfx}.conv3")
                _convert_ln(blk["ln3"], out, f"{pfx}.ln3")
                _convert_dense(blk["se_fc1"], out, f"{pfx}.se_fc1")
                _convert_dense(blk["se_fc2"], out, f"{pfx}.se_fc2")
                if "shortcut_conv" in blk:
                    _convert_conv2d(blk["shortcut_conv"], out, f"{pfx}.shortcut_conv")
                    _convert_ln(blk["shortcut_ln"], out, f"{pfx}.shortcut_ln")

        _convert_conv2d(params["mfa_s1_align"], out, "mfa_s1_align")
        _convert_ln(params["mfa_s1_ln"], out, "mfa_s1_ln")
        _convert_dense(params["mfa_proj"], out, "mfa_proj")
        _convert_ln(params["mfa_ln"], out, "mfa_ln")

        for idx in range(mcfg.num_layers):
            _convert_conformer_block(params[f"conformer_{idx}"], out, f"blocks.{idx}")
        _convert_head(params["head"], out, "head")
        return out

    if arch == "whisper_enc_powerset":
        enc = params["whisper_encoder"]
        _convert_conv1d(enc["conv1"], out, "whisper_encoder.conv1")
        _convert_conv1d(enc["conv2"], out, "whisper_encoder.conv2")
        out["whisper_encoder.embed_positions"] = _np(enc["embed_positions"]).copy()
        _convert_ln(enc["layer_norm"], out, "whisper_encoder.layer_norm")
        for idx in range(mcfg.whisper_encoder_layers):
            ly = enc[f"layer_{idx}"]
            pfx = f"whisper_encoder.layers.{idx}"
            _convert_ln(ly["self_attn_layer_norm"], out, f"{pfx}.self_attn_layer_norm")
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                _convert_dense(ly[proj], out, f"{pfx}.{proj}")
            _convert_ln(ly["final_layer_norm"], out, f"{pfx}.final_layer_norm")
            _convert_dense(ly["fc1"], out, f"{pfx}.fc1")
            _convert_dense(ly["fc2"], out, f"{pfx}.fc2")

        _convert_dense(params["enc_proj"], out, "enc_proj")
        _convert_ln(params["enc_proj_ln"], out, "enc_proj_ln")
        for idx in range(mcfg.whisper_head_layers):
            _convert_conformer_block(params[f"head_conformer_{idx}"], out, f"head_blocks.{idx}")
        _convert_head(params["head"], out, "head")
        return out

    raise ValueError(f"Unsupported architecture for weight conversion: {arch!r}")


def save_flax_as_safetensors(
    cfg: FlaxSegmentConfig,
    params: Dict[str, Any],
    output_dir: Union[str, Path],
) -> Path:
    """Save a Flax checkpoint directly as a PyTorch-compatible `model.safetensors` bundle."""
    from safetensors.numpy import save_file

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out / "config.json")
    cfg.save_yaml(out / "config.yml")
    state_np = flax_params_to_torch_state_dict(cfg, params)
    st_path = out / "model.safetensors"
    save_file(state_np, str(st_path))
    return st_path
