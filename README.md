# FlaxSegment

[![Python package](https://github.com/wq2012/FlaxSegment/actions/workflows/python-app.yml/badge.svg)](https://github.com/wq2012/FlaxSegment/actions/workflows/python-app.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI Version](https://img.shields.io/pypi/v/flaxsegment.svg)](https://pypi.org/project/flaxsegment/)
[![Hugging Face Collection](https://img.shields.io/badge/Hugging_Face-FlaxSegment_Collection-yellow.svg)](https://huggingface.co/collections/wq2012/flaxsegment)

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
pip install flaxsegment

# With JAX/Flax training support
pip install "flaxsegment[train]"

# With standalone PyTorch inference
pip install "flaxsegment[torch]"

# Full development & export environment (from source)
pip install -e ".[train,torch,export,dev]"
```

## Quickstart

### Zero-JAX ONNX Inference

```python
from flaxsegment import ONNXSegmenter

segmenter = ONNXSegmenter.from_pretrained("wq2012/flaxsegment-eres2-conformer", quantized=True)
result = segmenter.segment_audio("meeting.wav", chunk_duration_sec=10.0, step_duration_sec=1.0)

print(result.to_rttm(uri="meeting"))
curves = result.to_pyannote_compatible_curves()
```

### Standalone PyTorch Inference (Zero JAX)

```python
from flaxsegment.torch_models import TorchSegmenter

segmenter = TorchSegmenter.from_pretrained("wq2012/flaxsegment-whisper-tiny-enc-powerset", device="cpu")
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

All 8 clean-room checkpoints below are published under [`wq2012/flaxsegment`](https://huggingface.co/collections/wq2012/flaxsegment), trained in JAX/Flax strictly on open-source public data (**Tier-1 Permissive**: CC-BY-4.0 / CC0 / Apache-2.0, 167.8 h; **Tier-2 Extended CC-BY**: adds VoxConverse dev CC-BY-4.0, 202.0 h), exported with verified JAX ↔ PyTorch ↔ ONNX FP32 numerical parity (`<= 2.7e-5` max abs diff), and benchmarked on 10 s 16 kHz audio using 2-thread CPU `onnxruntime`.

| Hugging Face Repo | Arch | Data Tier / Loss | Params ⬇️ | ONNX FP32 / INT8 ⬇️ | Dev PIT / OSD / SCD ⬆️ | MLS-8 Blind Str / NIST ⬇️ | AMI IHM Blind Str / NIST ⬇️ | ONNX 2T Speed ⬆️ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`wq2012/flaxsegment-whisper-tiny-enc-powerset`](https://huggingface.co/wq2012/flaxsegment-whisper-tiny-enc-powerset)** *(default)* | `whisper_enc_powerset` | Tier-1 / Focal+SCD | 10.03M | 39.06 / 13.74 MB | **83.07%** / 72.18% / **63.95%** | **12.66% / 8.38%** | **19.07% / 6.22%** | 13.5× RT *(use FP32)* |
| **[`wq2012/flaxsegment-eres2-conformer`](https://huggingface.co/wq2012/flaxsegment-eres2-conformer)** *(edge INT8)* | `eres2_conformer_seg` | Tier-1 / Focal+SCD | 6.14M | 24.43 / **8.08 MB** | 80.21% / **73.30%** / 60.57% | 14.20% / 9.76% *(13.83% INT8)* | 20.45% / 7.63% | 20.8× RT *(99.6% INT8)* |
| **[`wq2012/flaxsegment-fbank-conformer-base-focal-scd`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-base-focal-scd)** | `fbank_conformer_base` | Tier-1 / Focal+SCD | 9.35M | 36.66 / 10.25 MB | 80.37% / 72.61% / 61.11% | **12.18% / 7.62%** | 20.98% / 7.79% | 13.2× RT *(99.0% INT8)* |
| [`wq2012/flaxsegment-fbank-conformer-base`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-base) | `fbank_conformer_base` | Tier-1 / CE | 9.35M | 36.66 / 10.25 MB | 77.71% / 68.09% / 25.26% | 13.72% / 9.39% | 22.12% / 8.33% | 10.9× RT *(100% INT8)* |
| [`wq2012/flaxsegment-fbank-conformer-base-extended-ccby`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-base-extended-ccby) | `fbank_conformer_base` | Tier-2 / Focal+SCD | 9.35M | 36.66 / 10.25 MB | 77.40% / 66.63% / 54.80% | 15.03% / 9.86% | 22.67% / 8.45% | 22.4× RT *(99.2% INT8)* |
| [`wq2012/flaxsegment-fbank-conformer-small`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-small) | `fbank_conformer_small` | Tier-1 / CE | 3.59M | 14.67 / **4.59 MB** | 76.63% / 65.61% / 22.84% | 14.62% / 9.78% | 23.62% / 9.51% | 32.6× RT *(99.6% INT8)* |
| [`wq2012/flaxsegment-sincnet-bilstm`](https://huggingface.co/wq2012/flaxsegment-sincnet-bilstm) | `sincnet_bilstm` | Tier-1 / CE | **1.47M** | **5.64 / 5.51 MB** | 77.36% / 62.40% / 22.85% | 22.48% / 16.25% | 24.54% / 10.71% | **43.0× RT** *(99.4% INT8)* |
| [`wq2012/flaxsegment-fbank-conformer-causal`](https://huggingface.co/wq2012/flaxsegment-fbank-conformer-causal) *(0-lookahead)* | `fbank_conformer_causal` | Tier-1 / CE | 3.97M | 16.12 / 5.02 MB | 68.21% / 57.01% / 22.37% | 26.72% / 20.61% | 33.81% / 20.34% | 24.1× RT *(99.8% INT8)* |
| *Reference: gated `pyannote/segmentation-3.0`* | *SincNet+BiLSTM* | *Multi-corpus (gated)* | *1.47M* | *PyTorch (HF token)* | *—* | *18.50% / 10.23%* | *19.26% / 6.49%* | *—* |

**Metrics Guide** (`⬆️` higher is better, `⬇️` lower is better):
- **`Params ⬇️` / `ONNX FP32 / INT8 ⬇️`**: Model parameter count (millions) and exported ONNX file size in MB for full-precision **FP32** vs. dynamic **INT8** quantized weights.
- **`Dev PIT / OSD / SCD ⬆️`**: Three held-out validation metrics (in `%`, at 50 Hz / 20 ms frames):
  - **PIT**: Permutation-Invariant 7-class powerset frame accuracy (`{∅, A, B, C, AB, AC, BC}`, optimal match over all 6 local speaker permutations per 10 s chunk).
  - **OSD**: Frame-level Overlapped Speech Detection F1 (frames with ≥ 2 simultaneously active speakers).
  - **SCD**: Event-level Speaker Change Detection F1 via one-to-one greedy matching within a `±250 ms` collar.
- **`MLS-8 Blind Str / NIST ⬇️`**: End-to-end Diarization Error Rate (**DER %**) on 40 unseen 8-language Multilingual LibriSpeech conversations (`diarizers v2.0.0`, shared `ECAPA-TDNN` speaker encoder, automatic speaker count, no oracle `K`): **Str** = Strict DER (`0.0 s` collar, overlapped speech included) / **NIST** = NIST DER (`±0.25 s` collar, overlapped speech excluded). Parenthetical *(e.g., `13.83% INT8`)* reports Strict DER with INT8 ONNX weights.
- **`AMI IHM Blind Str / NIST ⬇️`**: Same end-to-end **Strict / NIST DER (%)** protocol on 16 held-out real AMI Meeting Corpus Individual Headset Mix (`IHM` / Mix-Headset) test meetings.
- **`ONNX 2T Speed ⬆️`**: 2-thread CPU `onnxruntime` throughput as a multiple of real time (`× RT`, measured on 10 s 16 kHz audio; e.g., `20× RT` processes 10 s of audio in 0.5 s). Parenthetical `%` *(e.g., `99.6% INT8`)* is framewise argmax agreement between INT8 and FP32 ONNX predictions.

> **Quantization note:** All pure Fbank/SincNet/ERes2Net backbones quantize cleanly to dynamic INT8 (`>= 99.0%` framewise argmax agreement vs FP32). For `whisper_tiny_enc_powerset_permissive`, prefer FP32 (`model.safetensors` or `model_fp32.onnx`) due to higher dynamic-range sensitivity in pretrained Whisper attention projections.

## Testing

```bash
bash run_tests.sh
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
