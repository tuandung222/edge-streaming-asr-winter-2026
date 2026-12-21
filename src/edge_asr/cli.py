"""Unified CLI for edge-streaming-asr-winter-2026 (Tracks A, B, C, Benchmark & Service)."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from edge_asr.benchmark import run_benchmark_suite
from edge_asr.client import stream_wav_ws
from edge_asr.paths import get_models_dir
from edge_asr.release_gate import run_release_gate
from edge_asr.runtime_sherpa import MODEL_REGISTRY, SherpaStreamingAsrRunner, download_model_atomic
from edge_asr.service import run_server
from edge_asr.streaming_model import build_stateful_streaming_asr_onnx


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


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

    p_bench = sub.add_parser(
        "benchmark", help="Run manifest/sweep/concurrency Streaming ASR benchmark suite"
    )
    p_bench.add_argument("--backend", choices=["track_b", "sherpa"], default="track_b")
    p_bench.add_argument("--model", default="track_b_stateful_onnx")
    p_bench.add_argument("--models-dir", type=Path, default=get_models_dir())
    p_bench.add_argument("--manifest", type=Path, default=None)
    p_bench.add_argument("--chunks-ms", default="80,160,320")
    p_bench.add_argument("--threads", default="1,2")
    p_bench.add_argument("--decoding-methods", default="greedy_search")
    p_bench.add_argument("--concurrency", default="1,2")
    p_bench.add_argument("--runs", type=int, default=1)
    p_bench.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmark"))
    p_bench.add_argument("--plot-path", type=Path, default=None)

    p_srv = sub.add_parser("serve", help="Run local WebSocket + HTTP Streaming ASR daemon")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--backend", choices=["track_b", "sherpa"], default="track_b")
    p_srv.add_argument("--model", default="gipformer1.5-68m-vi-streaming-int8")
    p_srv.add_argument("--models-dir", type=Path, default=get_models_dir())
    p_srv.add_argument("--threads", type=int, default=2)
    p_srv.add_argument(
        "--decoding-method",
        choices=["greedy_search", "modified_beam_search"],
        default="greedy_search",
    )
    p_srv.add_argument("--max-streams", type=int, default=4)
    p_srv.add_argument("--api-key", default=None)
    p_srv.add_argument("--allowed-origins", default=None)

    p_cli = sub.add_parser(
        "client-stream", help="Stream a WAV file to a running WebSocket ASR service"
    )
    p_cli.add_argument("--url", default="ws://127.0.0.1:8765/v1/asr/stream")
    p_cli.add_argument("--wav", type=Path, required=True)
    p_cli.add_argument("--chunk-ms", type=int, default=100)
    p_cli.add_argument("--api-key", default=None)
    p_cli.add_argument("--realtime", action="store_true")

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

    if args.cmd == "benchmark":
        report = run_benchmark_suite(
            backend=args.backend,
            model_key=args.model,
            models_dir=args.models_dir,
            manifest_path=args.manifest,
            chunk_ms_list=_parse_int_list(args.chunks_ms),
            threads_list=_parse_int_list(args.threads),
            decoding_methods=_parse_str_list(args.decoding_methods),
            concurrency_list=_parse_int_list(args.concurrency),
            runs=args.runs,
            output_dir=args.output_dir,
            plot_path=args.plot_path or (args.output_dir / "benchmark_pareto.png"),
        )
        print(f"Benchmark complete ({len(report.results)} configs) -> {args.output_dir}")
        for r in report.results:
            print(
                f"  chunk={r.chunk_ms:>3}ms | th={r.num_threads} | conc={r.concurrency} "
                f"| rtf={r.rtf_mean:.5f} | p95={r.chunk_p95_ms:.3f}ms "
                f"| tp={r.throughput_x_realtime:.1f}x | flicker={r.partial_flicker_rate:.3f}"
            )
        return

    if args.cmd == "serve":
        origins = _parse_str_list(args.allowed_origins) if args.allowed_origins else None
        run_server(
            host=args.host,
            port=args.port,
            backend_name=args.backend,
            model_key=args.model,
            models_dir=args.models_dir,
            num_threads=args.threads,
            decoding_method=args.decoding_method,
            max_concurrent_streams=args.max_streams,
            api_key=args.api_key,
            allowed_origins=origins,
        )
        return

    if args.cmd == "client-stream":
        events, summary = stream_wav_ws(
            args.url,
            args.wav,
            chunk_ms=args.chunk_ms,
            api_key=args.api_key,
            realtime=args.realtime,
        )
        for ev in events:
            tag = "FINAL" if ev.get("type") == "final" else "PART "
            print(f"[{ev.get('timestamp_s', 0):6.2f}s] {tag}: {ev.get('text', '')}")
        if summary:
            print(f"\nSUMMARY: {summary}")
        return

    if args.cmd == "release-gate":
        manifest = run_release_gate(args.run_date, args.output_dir, args.report_md, args.force)
        print(f"gate_passed={manifest.gate_passed} | android_audit={manifest.android_audit_passed}")
        if not manifest.gate_passed:
            sys.exit(1)


if __name__ == "__main__":
    main()
