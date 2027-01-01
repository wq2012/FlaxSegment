# FlaxSegment

**FlaxSegment** is an independent, clean-room **Apache-2.0** framework for neural **speaker segmentation**, **voice activity detection (VAD)**, **overlapped speech detection (OSD)**, and **speaker change detection (SCD)** trained in **JAX/Flax** and deployed with **zero-JAX ONNX Runtime** and **standalone PyTorch** inference.

## Key Features

- **Unified 50 Hz (20 ms) Powerset + SCD Contract**:
  - Input: 16 kHz mono waveform `(B, T_wav)` (default 10.0 s = 160,000 samples, supporting dynamic length).
  - Outputs:
    - `powerset_log_probs`: `(B, T_frames, 7)` (class `0` = silence, `1..3` = single speakers, `4..6` = speaker pairs `[0+1, 0+2, 1+2]`).
    - `scd_logits`: `(B, T_frames)` frame-level speaker change boundary logits.
- **Zero-JAX Lightweight Base Package**:
  - `pip install flaxsegment` depends only on `numpy`, `scipy`, `soundfile`, `pyyaml`, `onnxruntime`, `huggingface-hub`, and `safetensors`.
  - Optional extras:
    - `flaxsegment[train]`: JAX, Flax, Optax, Orbax Checkpoint
    - `flaxsegment[torch]`: Standalone PyTorch (`TorchSegmenter`)
    - `flaxsegment[export]`: ONNX, `tf2onnx`, TensorFlow
- **6 Clean-Room Architectures** (all with verified JAX ↔ PyTorch ↔ ONNX numerical parity):
  1. `sincnet_bilstm`: 50 Hz clean-room SincNet frontend + 4-layer BiLSTM + 2-layer MLP
  2. `fbank_conformer_small`: 80-Mel Fbank + 2x Conv2D subsampling + 4-layer Conformer (`d_model=192`)
  3. `fbank_conformer_base`: 80-Mel Fbank + 2x Conv2D subsampling + 6-layer Conformer (`d_model=256`)
  4. `fbank_conformer_causal`: Causal 2x Conv2D subsampling + 4-layer Causal Conformer (causal depthwise convs + sliding-window ALiBi attention, ~2.0 s lookback) with exact offline-vs-streaming equivalence
  5. `eres2_conformer_seg`: ERes2Net-style multi-scale 2D Res2Net + SE stem with MFA + 4-layer Conformer
  6. `whisper_enc_powerset`: Permissive OpenAI Whisper audio encoder (`openai/whisper-tiny` or `openai/whisper-base`) + 2-layer Conformer powerset & SCD head
- **Multi-Task Losses & PIT Support**:
  - `powerset_ce`, `powerset_focal` (overlap-upweighted), `powerset_ce_scd` (dilated ±100 ms Gaussian/window SCD targets + PIT-invariant boundary consistency), plus optional permutation-invariant powerset loss (`pit_powerset=True`).
- **Drop-In Diarization Integration**:
  - Built-in sliding-window stitching (`segment_audio()`), `powerset_to_multilabel()`, `extract_vad()`, `extract_osd()`, `extract_scd()`, `to_rttm()`, and `to_pyannote_compatible_curves()` for seamless integration with `diarizers` and WhisperX-style pipelines.

## Installation

```bash
# Lightweight zero-JAX ONNX inference
pip install -e .

# With JAX/Flax training support
pip install -e ".[train]"

# With standalone PyTorch inference
pip install -e ".[torch]"

# Full development & export environment
pip install -e ".[train,torch,export,dev]"
```

## Quickstart

### Zero-JAX ONNX Inference

```python
from flaxsegment import ONNXSegmenter

segmenter = ONNXSegmenter.from_pretrained("path/to/exported_bundle")
result = segmenter.segment_audio("meeting.wav", chunk_duration_sec=10.0, step_duration_sec=1.0)

print(result.to_rttm(uri="meeting"))
curves = result.to_pyannote_compatible_curves()
```

### Standalone PyTorch Inference (Zero JAX)

```python
from flaxsegment.torch_models import TorchSegmenter

segmenter = TorchSegmenter.from_pretrained("path/to/exported_bundle", device="cpu")
result = segmenter.segment_audio("meeting.wav")
```

### Local Training & Export

```bash
# Smoke test on synthetic data
python scripts/train_local.py \
  --config configs/fbank_conformer_small_permissive.yml \
  --output-dir runs/smoke_test \
  --steps 20 \
  --batch-size 4 \
  --steps-per-loop 2

# Export Flax checkpoint to safetensors + dynamic FP32/INT8 ONNX
python scripts/export_model.py \
  --checkpoint-dir runs/smoke_test \
  --output-dir runs/smoke_test/export
```

## Pretrained Model Collection (Apache-2.0, Zero-Token)

All 8 clean-room checkpoints below are trained in JAX/Flax strictly on open-source public data (**Tier-1 Permissive**: CC-BY-4.0 / CC0 / Apache-2.0, 167.8 h; **Tier-2 Extended CC-BY**: adds VoxConverse dev CC-BY-4.0, 202.0 h), exported with verified JAX ↔ PyTorch ↔ ONNX FP32 numerical parity ($\le 2.7 \times 10^{-5}$ max abs diff), and benchmarked on 10 s 16 kHz audio using 2-thread CPU `onnxruntime`.

| Model | Arch | Data Tier / Loss | Params | ONNX FP32 / INT8 | Dev PIT Acc | Dev VAD F1 | Dev OSD F1 | Dev SCD@250ms | ONNX 2T Speed | INT8 Argmax Agree |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`whisper_tiny_enc_powerset_permissive`** | `whisper_enc_powerset` | Tier-1 / Focal+SCD | 10.03M | 39.06 / 13.74 MB | **83.07%** | **96.68%** | 72.18% | **63.95%** | 13.5× RT | 89.6% *(use FP32)* |
| **`eres2_conformer_seg_permissive`** | `eres2_conformer_seg` | Tier-1 / Focal+SCD | 6.14M | 24.43 / **8.08 MB** | 80.21% | 96.52% | **73.30%** | 60.57% | 20.8× RT | **99.6%** |
| **`fbank_conformer_base_focal_scd`** | `fbank_conformer_base` | Tier-1 / Focal+SCD | 9.35M | 36.66 / 10.25 MB | 80.37% | 96.09% | 72.61% | 61.11% | 13.2× RT | 99.0% |
| `fbank_conformer_base_permissive` | `fbank_conformer_base` | Tier-1 / CE | 9.35M | 36.66 / 10.25 MB | 77.71% | 95.39% | 68.09% | 25.26% | 10.9× RT | **100.0%** |
| `fbank_conformer_base_extended_ccby` | `fbank_conformer_base` | Tier-2 / Focal+SCD | 9.35M | 36.66 / 10.25 MB | 77.40% | 95.97% | 66.63% | 54.80% | 22.4× RT | 99.2% |
| `fbank_conformer_small_permissive` | `fbank_conformer_small` | Tier-1 / CE | 3.59M | 14.67 / **4.59 MB** | 76.63% | 95.69% | 65.61% | 22.84% | 32.6× RT | 99.6% |
| `sincnet_bilstm_permissive` | `sincnet_bilstm` | Tier-1 / CE | **1.47M** | **5.64 / 5.51 MB** | 77.36% | 95.65% | 62.40% | 22.85% | **43.0× RT** | 99.4% |
| `fbank_conformer_causal_permissive` *(0-lookahead)* | `fbank_conformer_causal` | Tier-1 / CE | 3.97M | 16.12 / 5.02 MB | 68.21% | 94.04% | 57.01% | 22.37% | 24.1× RT | 99.8% |

> **Quantization note:** All pure Fbank/SincNet/ERes2Net backbones quantize cleanly to dynamic INT8 (`>= 99.0%` framewise argmax agreement vs FP32). For `whisper_tiny_enc_powerset_permissive`, prefer FP32 (`model.safetensors` or `model_fp32.onnx`) due to higher dynamic-range sensitivity in pretrained Whisper attention projections.

## Testing

```bash
bash run_tests.sh
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
