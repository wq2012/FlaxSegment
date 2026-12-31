"""FlaxSegment: Open-source Apache-2.0 neural speaker segmentation & SCD framework.

Base imports are strictly zero-JAX and zero-PyTorch so production CPU inference
via `ONNXSegmenter` remains ultra-lightweight.
"""

from __future__ import annotations

from flaxsegment.audio import (
    build_dft_conv_kernels,
    build_mel_filterbank,
    compute_log_mel_fbank_numpy,
    compute_whisper_log_mel_numpy,
    load_audio_16k,
)
from flaxsegment.configs import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_LOSS_MODES,
    AudioConfig,
    DataConfig,
    FlaxSegmentConfig,
    LossConfig,
    ModelConfig,
    TrainConfig,
    preset_config,
)
from flaxsegment.metrics import (
    compute_binary_f1,
    compute_powerset_accuracy,
    evaluate_segmentation_batch,
    match_change_points,
)
from flaxsegment.onnx_runtime import ONNXSegmenter
from flaxsegment.powerset import (
    POWERSET_MAPPING,
    POWERSET_PERMUTATION_TABLE,
    Segment,
    SegmentationResult,
    derive_scd_targets_from_powerset,
    extract_osd,
    extract_scd,
    extract_vad,
    multilabel_to_powerset,
    powerset_to_multilabel,
    powerset_to_probs,
    segment_audio,
    to_pyannote_compatible_curves,
    to_rttm,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SUPPORTED_ARCHITECTURES",
    "SUPPORTED_LOSS_MODES",
    "AudioConfig",
    "ModelConfig",
    "LossConfig",
    "DataConfig",
    "TrainConfig",
    "FlaxSegmentConfig",
    "preset_config",
    "load_audio_16k",
    "build_mel_filterbank",
    "build_dft_conv_kernels",
    "compute_log_mel_fbank_numpy",
    "compute_whisper_log_mel_numpy",
    "POWERSET_MAPPING",
    "POWERSET_PERMUTATION_TABLE",
    "Segment",
    "SegmentationResult",
    "powerset_to_probs",
    "powerset_to_multilabel",
    "multilabel_to_powerset",
    "extract_vad",
    "extract_osd",
    "extract_scd",
    "derive_scd_targets_from_powerset",
    "segment_audio",
    "to_rttm",
    "to_pyannote_compatible_curves",
    "compute_binary_f1",
    "compute_powerset_accuracy",
    "match_change_points",
    "evaluate_segmentation_batch",
    "ONNXSegmenter",
]
