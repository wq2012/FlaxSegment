"""Model bundle management and Hugging Face Hub download utilities (zero JAX)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

DEFAULT_BUNDLE_FILES: Tuple[str, ...] = (
    "config.json",
    "config.yml",
    "model.safetensors",
    "model_fp32.onnx",
    "model_int8.onnx",
    "export_report.json",
)


def download_model_bundle(
    repo_id: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[Iterable[str]] = None,
) -> Path:
    """Download a FlaxSegment model bundle from Hugging Face Hub and return local directory."""
    from huggingface_hub import snapshot_download

    patterns = list(allow_patterns) if allow_patterns is not None else list(DEFAULT_BUNDLE_FILES)
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=patterns,
    )
    return Path(local_dir)
