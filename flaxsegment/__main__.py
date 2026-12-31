"""Command-line interface for FlaxSegment (`flaxsegment segment|export|train`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from flaxsegment.onnx_runtime import ONNXSegmenter


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="flaxsegment",
        description="FlaxSegment: Apache-2.0 speaker segmentation, VAD, OSD, and SCD.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seg = sub.add_parser("segment", help="Run speaker segmentation on an audio file.")
    p_seg.add_argument("--model", required=True, help="Local bundle directory or HF repo ID.")
    p_seg.add_argument("--audio", required=True, help="Path to input audio file.")
    p_seg.add_argument("--rttm-out", default=None, help="Optional path to save RTTM output.")
    p_seg.add_argument("--uri", default=None, help="Recording URI for RTTM output.")
    p_seg.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    p_seg.add_argument("--quantized", action="store_true", help="Use INT8 ONNX if available.")
    p_seg.add_argument("--step-sec", type=float, default=1.0, help="Sliding window step (sec).")

    args = parser.parse_args(argv)

    if args.command == "segment":
        if args.backend == "onnx":
            seg = ONNXSegmenter.from_pretrained(args.model, quantized=args.quantized)
        else:
            from flaxsegment.torch_models import TorchSegmenter

            seg = TorchSegmenter.from_pretrained(args.model)
        result = seg.segment_audio(args.audio, step_duration_sec=args.step_sec)
        uri = args.uri or Path(args.audio).stem
        rttm = result.to_rttm(uri=uri)
        if args.rttm_out:
            Path(args.rttm_out).write_text(rttm, encoding="utf-8")
        summary = {
            "audio": args.audio,
            "duration_sec": round(result.duration_sec, 3),
            "num_vad_segments": len(result.vad_segments),
            "num_osd_segments": len(result.osd_segments),
            "num_speaker_segments": len(result.speaker_segments),
            "num_scd_events": len(result.scd_timestamps),
        }
        print(json.dumps(summary, indent=2))
        if not args.rttm_out and rttm:
            print(rttm, end="")


if __name__ == "__main__":
    main()
