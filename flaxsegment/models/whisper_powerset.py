"""Architecture 6: Permissive Whisper Encoder + 2-layer Conformer Powerset/SCD Head.

Loads OpenAI Whisper encoder weights (`openai/whisper-tiny`, `openai/whisper-base`,
etc.) cleanly from Hugging Face `model.safetensors` directly into JAX/Flax without
requiring `transformers`, followed by a lightweight 2-layer Conformer segmentation head.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.models.layers import (
    ConformerBlock,
    PowersetSCDHead,
    WhisperLogMelFbank,
)


class WhisperEncoderLayer(nn.Module):
    """Exact Hugging Face / OpenAI Whisper Transformer encoder layer."""

    d_model: int
    num_heads: int
    ffn_dim: int
    dropout: float = 0.0

    @nn.compact
    def __call__(self, x: jnp.ndarray, *, deterministic: bool = True) -> jnp.ndarray:
        bsz, t_len, dim = x.shape
        head_dim = dim // self.num_heads
        scale = 1.0 / math.sqrt(float(head_dim))

        residual = x
        h = nn.LayerNorm(epsilon=1e-5, name="self_attn_layer_norm")(x)
        q = nn.Dense(dim, use_bias=True, name="q_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        # Whisper k_proj has no bias!
        k = nn.Dense(dim, use_bias=False, name="k_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        v = nn.Dense(dim, use_bias=True, name="v_proj")(h).reshape(
            bsz, t_len, self.num_heads, head_dim
        )
        logits = jnp.einsum("bthd,bshd->bhts", q, k) * scale
        probs = jax.nn.softmax(logits, axis=-1)
        probs = nn.Dropout(rate=self.dropout)(probs, deterministic=deterministic)
        ctx = jnp.einsum("bhts,bshd->bthd", probs, v).reshape(bsz, t_len, dim)
        attn_out = nn.Dense(dim, use_bias=True, name="out_proj")(ctx)
        attn_out = nn.Dropout(rate=self.dropout)(attn_out, deterministic=deterministic)
        x = residual + attn_out

        residual = x
        h = nn.LayerNorm(epsilon=1e-5, name="final_layer_norm")(x)
        h = nn.Dense(self.ffn_dim, use_bias=True, name="fc1")(h)
        h = jax.nn.gelu(h, approximate=False)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        h = nn.Dense(dim, use_bias=True, name="fc2")(h)
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)
        return residual + h


class WhisperAudioEncoder(nn.Module):
    """Exact OpenAI Whisper audio encoder (100 Hz Mel -> 50 Hz encoder representations)."""

    d_model: int = 384
    num_layers: int = 4
    num_heads: int = 6
    ffn_dim: int = 1536
    max_source_positions: int = 1500
    dropout: float = 0.0

    @nn.compact
    def __call__(self, log_mel: jnp.ndarray, *, deterministic: bool = True) -> jnp.ndarray:
        h = nn.Conv(
            features=self.d_model,
            kernel_size=(3,),
            strides=(1,),
            padding=((1, 1),),
            name="conv1",
        )(log_mel)
        h = jax.nn.gelu(h, approximate=False)
        h = nn.Conv(
            features=self.d_model,
            kernel_size=(3,),
            strides=(2,),
            padding=((1, 1),),
            name="conv2",
        )(h)
        h = jax.nn.gelu(h, approximate=False)

        pos_emb = self.param(
            "embed_positions",
            nn.initializers.normal(stddev=0.02),
            (self.max_source_positions, self.d_model),
        )
        t_len = h.shape[1]
        pos_idx = jnp.arange(t_len, dtype=jnp.int32) % self.max_source_positions
        h = h + jnp.asarray(pos_emb)[pos_idx][None, :, :]
        h = nn.Dropout(rate=self.dropout)(h, deterministic=deterministic)

        for idx in range(self.num_layers):
            h = WhisperEncoderLayer(
                d_model=self.d_model,
                num_heads=self.num_heads,
                ffn_dim=self.ffn_dim,
                dropout=self.dropout,
                name=f"layer_{idx}",
            )(h, deterministic=deterministic)

        return nn.LayerNorm(epsilon=1e-5, name="layer_norm")(h)


class WhisperEncoderPowersetSegmenter(nn.Module):
    """Whisper audio encoder + projection + 2-layer Conformer powerset & SCD head."""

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

        log_mel = WhisperLogMelFbank(
            sample_rate=self.cfg.audio.sample_rate,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=80,
            name="whisper_fbank",
        )(waveform)

        enc_h = WhisperAudioEncoder(
            d_model=mcfg.whisper_d_model,
            num_layers=mcfg.whisper_encoder_layers,
            num_heads=mcfg.whisper_encoder_heads,
            ffn_dim=mcfg.whisper_encoder_ffn_dim,
            max_source_positions=mcfg.whisper_max_source_positions,
            dropout=0.0 if mcfg.freeze_encoder else mcfg.dropout,
            name="whisper_encoder",
        )(log_mel, deterministic=deterministic)

        if mcfg.freeze_encoder:
            enc_h = jax.lax.stop_gradient(enc_h)

        h = nn.Dense(mcfg.whisper_head_dim, name="enc_proj")(enc_h)
        h = nn.LayerNorm(epsilon=1e-5, name="enc_proj_ln")(h)
        h = nn.Dropout(rate=mcfg.dropout)(h, deterministic=deterministic)

        for idx in range(mcfg.whisper_head_layers):
            h, _ = ConformerBlock(
                d_model=mcfg.whisper_head_dim,
                num_heads=mcfg.num_heads,
                conv_kernel_size=mcfg.conv_kernel_size,
                ffn_expansion=mcfg.ffn_expansion,
                causal=False,
                dropout=mcfg.dropout,
                name=f"head_conformer_{idx}",
            )(h, deterministic=deterministic)

        outputs = PowersetSCDHead(
            hidden_dim=mcfg.head_hidden_dim,
            num_powerset_classes=mcfg.num_powerset_classes,
            name="head",
        )(h)
        return outputs, None


def _resolve_whisper_safetensors(
    repo_or_dir: Union[str, Path],
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Locate `model.safetensors` (and optional `config.json`) locally or via HF Hub."""
    p = Path(repo_or_dir)
    if p.is_file():
        cfg_file = p.parent / "config.json"
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else None
        return p, cfg_data
    if p.is_dir():
        st_path = p / "model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"Expected {st_path} inside directory {p}")
        cfg_file = p / "config.json"
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else None
        return st_path, cfg_data

    from huggingface_hub import hf_hub_download

    st_path = Path(hf_hub_download(repo_id=str(repo_or_dir), filename="model.safetensors"))
    cfg_data = None
    try:
        cfg_path = Path(hf_hub_download(repo_id=str(repo_or_dir), filename="config.json"))
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return st_path, cfg_data


def load_whisper_encoder_weights_into_flax(
    params: Dict[str, Any],
    repo_or_dir: Union[str, Path] = "openai/whisper-tiny",
) -> Tuple[Dict[str, Any], int]:
    """Load pretrained OpenAI Whisper encoder weights cleanly into a Flax params pytree.

    Returns `(updated_params, num_tensors_loaded)`.
    """
    from safetensors.numpy import load_file

    st_path, _ = _resolve_whisper_safetensors(repo_or_dir)
    tensors = load_file(str(st_path))

    def _get(key: str) -> np.ndarray:
        if key in tensors:
            return tensors[key]
        alt = key[len("model.") :] if key.startswith("model.") else f"model.{key}"
        if alt in tensors:
            return tensors[alt]
        raise KeyError(f"Tensor {key!r} not found in {st_path}")

    new_params = jax.tree_util.tree_map(lambda x: x, params)
    enc = dict(new_params["whisper_encoder"])
    loaded = 0

    # Conv1d weights: PyTorch (C_out, C_in, K) -> Flax (K, C_in, C_out)
    for cname in ("conv1", "conv2"):
        cdict = dict(enc[cname])
        w = np.transpose(_get(f"model.encoder.{cname}.weight"), (2, 1, 0))
        b = _get(f"model.encoder.{cname}.bias")
        cdict["kernel"] = jnp.asarray(w, dtype=cdict["kernel"].dtype)
        cdict["bias"] = jnp.asarray(b, dtype=cdict["bias"].dtype)
        enc[cname] = cdict
        loaded += 2

    pos_w = _get("model.encoder.embed_positions.weight")
    enc["embed_positions"] = jnp.asarray(pos_w, dtype=enc["embed_positions"].dtype)
    loaded += 1

    ln_dict = dict(enc["layer_norm"])
    ln_dict["scale"] = jnp.asarray(
        _get("model.encoder.layer_norm.weight"), dtype=ln_dict["scale"].dtype
    )
    ln_dict["bias"] = jnp.asarray(
        _get("model.encoder.layer_norm.bias"), dtype=ln_dict["bias"].dtype
    )
    enc["layer_norm"] = ln_dict
    loaded += 2

    layer_idx = 0
    while f"layer_{layer_idx}" in enc:
        prefix = f"model.encoder.layers.{layer_idx}"
        ldict = dict(enc[f"layer_{layer_idx}"])

        for ln_name in ("self_attn_layer_norm", "final_layer_norm"):
            sub = dict(ldict[ln_name])
            sub["scale"] = jnp.asarray(
                _get(f"{prefix}.{ln_name}.weight"), dtype=sub["scale"].dtype
            )
            sub["bias"] = jnp.asarray(
                _get(f"{prefix}.{ln_name}.bias"), dtype=sub["bias"].dtype
            )
            ldict[ln_name] = sub
            loaded += 2

        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sub = dict(ldict[proj])
            w = _get(f"{prefix}.self_attn.{proj}.weight").T
            sub["kernel"] = jnp.asarray(w, dtype=sub["kernel"].dtype)
            loaded += 1
            if "bias" in sub:
                b = _get(f"{prefix}.self_attn.{proj}.bias")
                sub["bias"] = jnp.asarray(b, dtype=sub["bias"].dtype)
                loaded += 1
            ldict[proj] = sub

        for fc in ("fc1", "fc2"):
            sub = dict(ldict[fc])
            sub["kernel"] = jnp.asarray(
                _get(f"{prefix}.{fc}.weight").T, dtype=sub["kernel"].dtype
            )
            sub["bias"] = jnp.asarray(
                _get(f"{prefix}.{fc}.bias"), dtype=sub["bias"].dtype
            )
            ldict[fc] = sub
            loaded += 2

        enc[f"layer_{layer_idx}"] = ldict
        layer_idx += 1

    new_params["whisper_encoder"] = enc
    return new_params, loaded
