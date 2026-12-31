"""Configuration dataclasses and YAML/JSON serialization for FlaxSegment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

SUPPORTED_ARCHITECTURES: Tuple[str, ...] = (
    "sincnet_bilstm",
    "fbank_conformer_small",
    "fbank_conformer_base",
    "fbank_conformer_causal",
    "eres2_conformer_seg",
    "whisper_enc_powerset",
)

SUPPORTED_LOSS_MODES: Tuple[str, ...] = (
    "powerset_ce",
    "powerset_focal",
    "powerset_ce_scd",
)


@dataclass
class AudioConfig:
    """Audio & acoustic feature extraction parameters (50 Hz segmentation contract)."""

    sample_rate: int = 16000
    chunk_duration_sec: float = 10.0
    frame_stride_samples: int = 320  # 20 ms -> 50 Hz (500 frames per 10s)
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    fmin: float = 20.0
    fmax: float = 7600.0
    eps: float = 1e-6

    @property
    def chunk_samples(self) -> int:
        return int(round(self.sample_rate * self.chunk_duration_sec))

    @property
    def chunk_frames(self) -> int:
        return self.chunk_samples // self.frame_stride_samples

    @property
    def frame_duration_sec(self) -> float:
        return float(self.frame_stride_samples) / float(self.sample_rate)

    @property
    def frame_rate_hz(self) -> float:
        return float(self.sample_rate) / float(self.frame_stride_samples)


@dataclass
class ModelConfig:
    """Neural architecture hyperparameters covering all 6 FlaxSegment variants."""

    architecture: str = "fbank_conformer_small"
    num_powerset_classes: int = 7
    max_speakers_per_chunk: int = 3
    max_active_speakers: int = 2
    enable_scd_head: bool = True

    # Shared Conformer / MLP / BiLSTM hyperparameters
    d_model: int = 192
    num_layers: int = 4
    num_heads: int = 4
    conv_kernel_size: int = 15
    ffn_expansion: int = 4
    dropout: float = 0.1
    subsampling_channels: int = 32
    head_hidden_dim: int = 192

    # Causal streaming Conformer hyperparameters
    causal: bool = False
    max_cache_frames: int = 100  # 100 frames @ 50 Hz = 2.0s lookback

    # SincNet + BiLSTM hyperparameters
    sincnet_out_channels: int = 80
    sincnet_kernel_size: int = 251
    sincnet_hidden_channels: int = 60
    bilstm_hidden_size: int = 128
    bilstm_num_layers: int = 4
    mlp_hidden_dim: int = 128

    # ERes2Net + Conformer hyperparameters
    eres2_channels: List[int] = field(default_factory=lambda: [32, 64, 96])
    eres2_num_blocks: List[int] = field(default_factory=lambda: [2, 2, 2])
    eres2_scale: int = 4
    eres2_se_reduction: int = 4

    # Whisper encoder + powerset head hyperparameters
    whisper_model_id: str = "openai/whisper-tiny"
    whisper_d_model: int = 384
    whisper_encoder_layers: int = 4
    whisper_encoder_heads: int = 6
    whisper_encoder_ffn_dim: int = 1536
    whisper_max_source_positions: int = 1500
    freeze_encoder: bool = False
    whisper_head_layers: int = 2
    whisper_head_dim: int = 192


@dataclass
class LossConfig:
    """Loss configuration for powerset segmentation and auxiliary SCD."""

    mode: str = "powerset_ce_scd"
    pit_powerset: bool = False
    focal_gamma: float = 2.0
    overlap_class_weight: float = 2.0
    silence_class_weight: float = 1.0
    single_class_weight: float = 1.0
    scd_loss_weight: float = 0.5
    scd_focal_gamma: float = 2.0
    scd_pos_weight: float = 4.0
    scd_dilation_frames: int = 5  # +/-5 frames @ 50 Hz = +/-100ms
    scd_target_mode: str = "gaussian"  # "gaussian" or "window"
    scd_gaussian_sigma: float = 2.0
    boundary_consistency_weight: float = 0.25


@dataclass
class DataConfig:
    """Training and validation corpus configuration."""

    license_tier: str = "permissive"  # "permissive" or "extended_ccby"
    train_shard_glob: str = "train_shard_*.npz"
    dev_shard_glob: str = "dev_shard_*.npz"
    augment_gain_db: float = 6.0
    augment_noise_prob: float = 0.3
    augment_noise_std_max: float = 0.015
    augment_polarity_prob: float = 0.5


@dataclass
class TrainConfig:
    """Optimization, schedule, and TPU multi-step execution parameters."""

    seed: int = 42
    total_steps: int = 40000
    batch_size: int = 64
    steps_per_loop: int = 10  # jax.lax.scan micro-steps per host dispatch
    learning_rate: float = 5e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 2000
    weight_decay: float = 1e-2
    grad_clip_norm: float = 5.0
    ema_decay: float = 0.999
    log_every_steps: int = 200
    eval_every_steps: int = 2000
    save_every_steps: int = 2000


@dataclass
class FlaxSegmentConfig:
    """Top-level configuration container for FlaxSegment models and training runs."""

    name: str = "fbank_conformer_small_permissive"
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if self.model.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture={self.model.architecture!r}; "
                f"expected one of {SUPPORTED_ARCHITECTURES}"
            )
        if self.loss.mode not in SUPPORTED_LOSS_MODES:
            raise ValueError(
                f"Unsupported loss.mode={self.loss.mode!r}; "
                f"expected one of {SUPPORTED_LOSS_MODES}"
            )
        if self.audio.sample_rate != 16000:
            raise ValueError(
                f"FlaxSegment requires 16000 Hz audio; got {self.audio.sample_rate}"
            )
        if self.audio.frame_stride_samples != 320:
            raise ValueError(
                f"FlaxSegment unified contract requires frame_stride_samples=320 (50 Hz); "
                f"got {self.audio.frame_stride_samples}"
            )
        if self.model.num_powerset_classes != 7:
            raise ValueError(
                f"Expected 7 powerset classes (0=sil, 1..3=single, 4..6=pairs); "
                f"got {self.model.num_powerset_classes}"
            )
        if self.model.architecture == "fbank_conformer_causal" and not self.model.causal:
            raise ValueError("`fbank_conformer_causal` requires `model.causal=True`.")
        if self.loss.scd_target_mode not in ("gaussian", "window"):
            raise ValueError(
                f"Unsupported scd_target_mode={self.loss.scd_target_mode!r}; "
                f"expected 'gaussian' or 'window'"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FlaxSegmentConfig":
        cfg = cls(
            name=str(data.get("name", "flaxsegment_model")),
            audio=AudioConfig(**data.get("audio", {})),
            model=ModelConfig(**data.get("model", {})),
            loss=LossConfig(**data.get("loss", {})),
            data=DataConfig(**data.get("data", {})),
            train=TrainConfig(**data.get("train", {})),
        )
        cfg.validate()
        return cfg

    def save_yaml(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )
        return out

    @classmethod
    def load_yaml(cls, path: Union[str, Path]) -> "FlaxSegmentConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "FlaxSegmentConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)


def preset_config(architecture: str, name: Optional[str] = None) -> FlaxSegmentConfig:
    """Create a canonical default configuration for any of the 6 architectures."""
    if architecture == "sincnet_bilstm":
        cfg = FlaxSegmentConfig(
            name=name or "sincnet_bilstm",
            model=ModelConfig(
                architecture="sincnet_bilstm",
                sincnet_out_channels=80,
                sincnet_kernel_size=251,
                sincnet_hidden_channels=60,
                bilstm_hidden_size=128,
                bilstm_num_layers=4,
                mlp_hidden_dim=128,
                dropout=0.1,
                causal=False,
            ),
        )
    elif architecture == "fbank_conformer_small":
        cfg = FlaxSegmentConfig(
            name=name or "fbank_conformer_small",
            model=ModelConfig(
                architecture="fbank_conformer_small",
                d_model=192,
                num_layers=4,
                num_heads=4,
                conv_kernel_size=15,
                ffn_expansion=4,
                subsampling_channels=32,
                head_hidden_dim=192,
                dropout=0.1,
                causal=False,
            ),
        )
    elif architecture == "fbank_conformer_base":
        cfg = FlaxSegmentConfig(
            name=name or "fbank_conformer_base",
            model=ModelConfig(
                architecture="fbank_conformer_base",
                d_model=256,
                num_layers=6,
                num_heads=4,
                conv_kernel_size=15,
                ffn_expansion=4,
                subsampling_channels=32,
                head_hidden_dim=256,
                dropout=0.1,
                causal=False,
            ),
        )
    elif architecture == "fbank_conformer_causal":
        cfg = FlaxSegmentConfig(
            name=name or "fbank_conformer_causal",
            model=ModelConfig(
                architecture="fbank_conformer_causal",
                d_model=200,
                num_layers=4,
                num_heads=4,
                conv_kernel_size=15,
                ffn_expansion=4,
                subsampling_channels=48,
                head_hidden_dim=200,
                dropout=0.1,
                causal=True,
                max_cache_frames=100,
            ),
        )
    elif architecture == "eres2_conformer_seg":
        cfg = FlaxSegmentConfig(
            name=name or "eres2_conformer_seg",
            model=ModelConfig(
                architecture="eres2_conformer_seg",
                d_model=240,
                num_layers=4,
                num_heads=4,
                conv_kernel_size=15,
                ffn_expansion=4,
                head_hidden_dim=240,
                eres2_channels=[32, 64, 96],
                eres2_num_blocks=[2, 2, 2],
                eres2_scale=4,
                eres2_se_reduction=4,
                dropout=0.1,
                causal=False,
            ),
        )
    elif architecture == "whisper_enc_powerset":
        cfg = FlaxSegmentConfig(
            name=name or "whisper_enc_powerset",
            model=ModelConfig(
                architecture="whisper_enc_powerset",
                whisper_model_id="openai/whisper-tiny",
                whisper_d_model=384,
                whisper_encoder_layers=4,
                whisper_encoder_heads=6,
                whisper_encoder_ffn_dim=1536,
                whisper_max_source_positions=1500,
                freeze_encoder=False,
                whisper_head_layers=2,
                whisper_head_dim=192,
                num_heads=4,
                conv_kernel_size=15,
                ffn_expansion=4,
                head_hidden_dim=192,
                dropout=0.1,
                causal=False,
            ),
        )
    else:
        raise ValueError(
            f"Unsupported architecture={architecture!r}; expected one of {SUPPORTED_ARCHITECTURES}"
        )
    cfg.validate()
    return cfg
