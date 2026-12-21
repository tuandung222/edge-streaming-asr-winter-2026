"""Unified CLI for edge-streaming-asr-winter-2026 (Tracks A, B, and C)."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from edge_asr.paths import get_models_dir
from edge_asr.release_gate import run_release_gate
from edge_asr.runtime_sherpa import MODEL_REGISTRY, SherpaStreamingAsrRunner, download_model_atomic
from edge_asr.streaming_model import build_stateful_streaming_asr_onnx


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="edge-asr", description="Edge Streaming ASR CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="List verified sherpa-onnx models")

    p_dl = sub.add_parser("download", help="Download a model atomically with SHA-256")
    p_dl.add_argument("model_key", choices=sorted(MODEL_REGISTRY))
    p_dl.add_argument("--dest", type=Path, default=get_models_dir())
    p_dl.add_argument("--sha256", default=None)

    p_exp = sub.add_parser("export-demo", help="Export Track B stateful streaming ONNX model")
    p_exp.add_argument("--out", type=Path, default=Path("artifacts/streaming_asr_fp32.onnx"))

    p_wav = sub.add_parser("stream-wav", help="Stream a 16 kHz WAV file via sherpa-onnx")
    p_wav.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    p_wav.add_argument("--models-dir", type=Path, default=get_models_dir())
    p_wav.add_argument("--wav", type=Path, required=True)
    p_wav.add_argument("--chunk-ms", type=int, default=100)
    p_wav.add_argument("--threads", type=int, default=2)
    p_wav.add_argument(
        "--decoding-method",
        choices=["greedy_search", "modified_beam_search"],
        default="greedy_search",
    )
    p_wav.add_argument("--realtime", action="store_true")

    p_mic = sub.add_parser("stream-mic", help="Stream live microphone via sherpa-onnx")
    p_mic.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    p_mic.add_argument("--models-dir", type=Path, default=get_models_dir())
    p_mic.add_argument("--chunk-ms", type=int, default=100)
    p_mic.add_argument("--threads", type=int, default=2)
    p_mic.add_argument(
        "--decoding-method",
        choices=["greedy_search", "modified_beam_search"],
        default="greedy_search",
    )
    p_mic.add_argument("--max-seconds", type=float, default=20.0)

    p_gate = sub.add_parser("release-gate", help="Run fail-closed release gate pipeline")
    p_gate.add_argument("--run-date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    p_gate.add_argument("--output-dir", type=Path, default=Path("artifacts/release-gate"))
    p_gate.add_argument("--report-md", type=Path, default=Path("reports/latest-release-gate.qmd"))
    p_gate.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "list-models":
        for key, spec in MODEL_REGISTRY.items():
            print(f"{key:<28} | {spec.mode:<14} | {spec.language:<18} | ~{spec.approx_mb:>3} MB")
        return

    if args.cmd == "download":
        path, digest = download_model_atomic(args.model_key, args.dest, args.sha256)
        print(f"Downloaded {args.model_key} -> {path} | sha256={digest or '(cached dir)'}")
        return

    if args.cmd == "export-demo":
        out, _ = build_stateful_streaming_asr_onnx(args.out)
        print(f"Exported Track B stateful ONNX model -> {out} ({out.stat().st_size / 1024:.2f} KB)")
        return

    if args.cmd == "stream-wav":
        runner = SherpaStreamingAsrRunner(
            args.model,
            args.models_dir,
            num_threads=args.threads,
            decoding_method=args.decoding_method,
        )
        events, summary = runner.stream_wav_file(args.wav, args.chunk_ms, realtime=args.realtime)
        for ev in events:
            tag = "FINAL" if ev.is_final else "PART "
            print(f"[{ev.timestamp_s:6.2f}s | {ev.infer_ms:5.1f} ms] {tag}: {ev.text}")
        print(f"\nSUMMARY: {summary.model_dump_json()}")
        return

    if args.cmd == "stream-mic":
        runner = SherpaStreamingAsrRunner(
            args.model,
            args.models_dir,
            num_threads=args.threads,
            decoding_method=args.decoding_method,
        )
        print(
            f"Listening for {args.max_seconds:.0f}s using {args.model} (chunk={args.chunk_ms}ms)..."
        )
        events, summary = runner.stream_microphone(args.chunk_ms, args.max_seconds)
        for ev in events:
            tag = "FINAL" if ev.is_final else "PART "
            print(f"[{ev.timestamp_s:6.2f}s | {ev.infer_ms:5.1f} ms] {tag}: {ev.text}")
        print(f"\nSUMMARY: {summary.model_dump_json()}")
        return

    if args.cmd == "release-gate":
        manifest = run_release_gate(args.run_date, args.output_dir, args.report_md, args.force)
        print(f"gate_passed={manifest.gate_passed} | android_audit={manifest.android_audit_passed}")
        if not manifest.gate_passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
