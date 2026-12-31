"""Configuration, YAML ablation suite, version consistency, and zero-JAX import tests."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest

import flaxsegment
from flaxsegment.configs import (
    SUPPORTED_ARCHITECTURES,
    FlaxSegmentConfig,
    preset_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"

EXPECTED_CONFIGS = [
    "sincnet_bilstm_permissive.yml",
    "fbank_conformer_small_permissive.yml",
    "fbank_conformer_base_permissive.yml",
    "fbank_conformer_base_focal_scd.yml",
    "fbank_conformer_base_extended_ccby.yml",
    "fbank_conformer_causal_permissive.yml",
    "eres2_conformer_seg_permissive.yml",
    "whisper_tiny_enc_powerset_permissive.yml",
]


def test_version_consistency() -> None:
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, flags=re.MULTILINE)
    m_su = re.search(r'^VERSION\s*=\s*"([^"]+)"', setup_text, flags=re.MULTILINE)
    assert m_py is not None
    assert m_su is not None
    assert flaxsegment.__version__ == m_py.group(1) == m_su.group(1)


def test_zero_jax_zero_torch_base_import() -> None:
    code = (
        "import sys, flaxsegment; "
        "assert 'jax' not in sys.modules, 'jax imported by base flaxsegment'; "
        "assert 'flax' not in sys.modules, 'flax imported by base flaxsegment'; "
        "assert 'torch' not in sys.modules, 'torch imported by base flaxsegment'; "
        "assert 'tensorflow' not in sys.modules, 'tensorflow imported by base flaxsegment'; "
        "print(flaxsegment.__version__)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == flaxsegment.__version__


@pytest.mark.parametrize("cfg_name", EXPECTED_CONFIGS)
def test_yaml_configs_load_and_roundtrip(cfg_name: str, tmp_path: Path) -> None:
    path = CONFIG_DIR / cfg_name
    assert path.exists(), f"Missing ablation config: {path}"
    cfg = FlaxSegmentConfig.load_yaml(path)
    cfg.validate()
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.frame_stride_samples == 320
    assert cfg.audio.chunk_frames == 500
    assert cfg.model.num_powerset_classes == 7

    json_path = cfg.save_json(tmp_path / "config.json")
    cfg2 = FlaxSegmentConfig.load_json(json_path)
    assert cfg2.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_preset_configs_valid(arch: str) -> None:
    cfg = preset_config(arch)
    cfg.validate()
    assert cfg.model.architecture == arch


def test_public_hygiene_no_internal_references() -> None:
    forbidden = (
        "/cns/",
        "deepmind-dynamic",
        "viglobal",
        "xm_abc",
        "gdm-resources",
    )
    for rel_dir in ("flaxsegment", "configs", "scripts", "tests"):
        for file_path in (REPO_ROOT / rel_dir).rglob("*"):
            if not file_path.is_file() or file_path.name == "test_configs_and_version.py":
                continue
            if file_path.suffix not in (".py", ".yml", ".yaml", ".json", ".md", ".sh", ".toml"):
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in text, f"Forbidden internal token {tok!r} found in {file_path}"
