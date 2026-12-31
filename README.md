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

## Testing

```bash
bash run_tests.sh
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
