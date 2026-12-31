"""Zero-JAX, zero-PyTorch ONNX Runtime inference engine for FlaxSegment.

Supports both:
  - Offline dynamic-length ONNX models (`waveform` -> `powerset_log_probs`, `scd_logits`)
  - Stateful streaming causal ONNX models (`waveform` + `state_in_*` -> outputs + `state_out_*`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from flaxsegment.audio import load_audio_16k, pad_waveform_to_stride
from flaxsegment.configs import FlaxSegmentConfig
from flaxsegment.powerset import (
    SegmentationResult,
    extract_osd,
    extract_scd,
    extract_vad,
    powerset_to_multilabel,
    segment_audio,
    to_pyannote_compatible_curves,
    to_rttm,
)


class ONNXSegmenter:
    """Lightweight CPU/GPU ONNX Runtime segmenter (zero JAX, zero PyTorch)."""

    def __init__(
        self,
        onnx_path: Union[str, Path],
        cfg: Union[FlaxSegmentConfig, str, Path],
        *,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 2,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        if isinstance(cfg, FlaxSegmentConfig):
            self.cfg = cfg
        else:
            p = Path(cfg)
            self.cfg = (
                FlaxSegmentConfig.load_json(p)
                if p.suffix == ".json"
                else FlaxSegmentConfig.load_yaml(p)
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.input_specs = {i.name: i for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.state_input_names = sorted(
            name for name in self.input_specs if name.startswith("state_in_")
        )
        self.state_output_names = sorted(
            name for name in self.output_names if name.startswith("state_out_")
        )
        self.is_stateful = len(self.state_input_names) > 0

    @classmethod
    def from_pretrained(
        cls,
        model_dir_or_repo: Union[str, Path],
        *,
        quantized: bool = False,
        revision: Optional[str] = None,
        providers: Optional[Sequence[str]] = None,
        intra_op_num_threads: int = 2,
    ) -> "ONNXSegmenter":
        """Load an exported ONNX bundle from a local directory or Hugging Face Hub repo."""
        path = Path(model_dir_or_repo)
        if not path.is_dir():
            from flaxsegment.hub import download_model_bundle

            path = download_model_bundle(str(model_dir_or_repo), revision=revision)

        cfg_path = path / "config.json" if (path / "config.json").exists() else path / "config.yml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.json / config.yml in {path}")

        onnx_file = path / ("model_int8.onnx" if quantized else "model_fp32.onnx")
        if not onnx_file.exists():
            alt = path / ("model_fp32.onnx" if quantized else "model_int8.onnx")
            if alt.exists():
                onnx_file = alt
            else:
                raise FileNotFoundError(f"No ONNX model found in {path}")

        return cls(
            onnx_path=onnx_file,
            cfg=cfg_path,
            providers=providers,
            intra_op_num_threads=intra_op_num_threads,
        )

    def init_stream_state(self, batch_size: int = 1) -> Dict[str, np.ndarray]:
        """Allocate fresh zero-initialized ONNX state tensors for streaming inference."""
        state: Dict[str, np.ndarray] = {}
        for name in self.state_input_names:
            spec = self.input_specs[name]
            shape = [
                batch_size if (d is None or isinstance(d, str)) else int(d)
                for d in spec.shape
            ]
            dtype = np.int32 if "int32" in spec.type else np.float32
            state[name] = np.zeros(tuple(shape), dtype=dtype)
        return state

    def predict_chunk(
        self,
        waveform: np.ndarray,
        state: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """Run ONNX inference on `(B, T_wav)` or `(T_wav,)` 16 kHz audio."""
        arr = np.asarray(waveform, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        padded, orig_len = pad_waveform_to_stride(arr, self.cfg.audio.frame_stride_samples)
        expected_frames = max(1, orig_len // self.cfg.audio.frame_stride_samples)

        bsz = padded.shape[0]
        feeds: Dict[str, np.ndarray] = {"waveform": padded.astype(np.float32)}
        if self.is_stateful:
            cur_state = self.init_stream_state(batch_size=bsz) if state is None else state
            for name in self.state_input_names:
                feeds[name] = cur_state[name]

        raw_outs = self.session.run(self.output_names, feeds)
        out_map = dict(zip(self.output_names, raw_outs))
        ps_lp = np.asarray(out_map["powerset_log_probs"], dtype=np.float32)
        scd_lg = np.asarray(out_map["scd_logits"], dtype=np.float32)

        if orig_len % self.cfg.audio.frame_stride_samples == 0 and orig_len > 0:
            ps_lp = ps_lp[:, :expected_frames, :]
            scd_lg = scd_lg[:, :expected_frames]

        next_state: Optional[Dict[str, np.ndarray]] = None
        if self.is_stateful:
            next_state = {
                in_name: out_map[out_name]
                for in_name, out_name in zip(self.state_input_names, self.state_output_names)
            }

        if squeeze:
            return ps_lp[0], scd_lg[0], next_state
        return ps_lp, scd_lg, next_state

    def segment_audio(
        self,
        audio_or_path: Union[str, Path, np.ndarray],
        *,
        sample_rate: Optional[int] = None,
        chunk_duration_sec: float = 10.0,
        step_duration_sec: float = 1.0,
        batch_size: int = 8,
        **kwargs: Any,
    ) -> SegmentationResult:
        """Run sliding-window segmentation & stitching over an arbitrary-length recording."""
        wav = load_audio_16k(
            audio_or_path, sample_rate=sample_rate, target_sr=self.cfg.audio.sample_rate
        )

        def _predict_batch(batch_wav: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if self.is_stateful:
                # Run chunk-by-chunk with fresh state per independent sliding window
                ps_list = []
                scd_list = []
                for idx in range(batch_wav.shape[0]):
                    ps_i, scd_i, _ = self.predict_chunk(batch_wav[idx : idx + 1], state=None)
                    ps_list.append(ps_i)
                    scd_list.append(scd_i)
                return np.concatenate(ps_list, axis=0), np.concatenate(scd_list, axis=0)
            ps_lp, scd_lg, _ = self.predict_chunk(batch_wav)
            return ps_lp, scd_lg

        return segment_audio(
            _predict_batch,
            wav,
            sample_rate=self.cfg.audio.sample_rate,
            chunk_duration_sec=chunk_duration_sec,
            step_duration_sec=step_duration_sec,
            batch_size=batch_size,
            **kwargs,
        )

    @staticmethod
    def powerset_to_multilabel(
        powerset_log_probs: np.ndarray, *, soft: bool = True
    ) -> np.ndarray:
        return powerset_to_multilabel(powerset_log_probs, is_log_probs=True, soft=soft)

    @staticmethod
    def extract_vad(powerset_log_probs: np.ndarray, **kwargs: Any):
        return extract_vad(powerset_log_probs, is_log_probs=True, **kwargs)

    @staticmethod
    def extract_osd(powerset_log_probs: np.ndarray, **kwargs: Any):
        return extract_osd(powerset_log_probs, is_log_probs=True, **kwargs)

    @staticmethod
    def extract_scd(scd_logits: np.ndarray, **kwargs: Any):
        return extract_scd(scd_logits, is_logits=True, **kwargs)

    @staticmethod
    def to_rttm(result: SegmentationResult, uri: str = "recording") -> str:
        return to_rttm(result.speaker_segments, uri=uri)

    @staticmethod
    def to_pyannote_compatible_curves(result: SegmentationResult) -> Dict[str, Any]:
        return to_pyannote_compatible_curves(result)
