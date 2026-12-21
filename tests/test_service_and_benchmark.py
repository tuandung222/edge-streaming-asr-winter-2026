"""Tests for Streaming ASR Benchmark Harness & Local WebSocket/HTTP Service."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiohttp
from aiohttp import web

from edge_asr.audio import generate_synthetic_speech_wav, write_wav_pcm16
from edge_asr.benchmark import (
    compute_partial_stability,
    load_manifest_jsonl,
    run_benchmark_suite,
)
from edge_asr.client import async_stream_wav_ws, async_transcribe_wav_http
from edge_asr.runtime_sherpa import TranscriptEvent
from edge_asr.service import TrackBServiceBackend, create_asr_app


def test_partial_stability_monotonic_vs_flicker() -> None:
    monotonic = [
        TranscriptEvent(text="xin chào", is_final=False, timestamp_s=0.5, infer_ms=5.0),
        TranscriptEvent(text="xin chào bạn", is_final=False, timestamp_s=1.0, infer_ms=5.0),
        TranscriptEvent(text="xin chào bạn nhé", is_final=False, timestamp_s=1.5, infer_ms=5.0),
        TranscriptEvent(text="xin chào bạn nhé", is_final=True, timestamp_s=2.0, infer_ms=5.0),
    ]
    res_m = compute_partial_stability(monotonic)
    assert res_m["revisions"] == 0
    assert res_m["flicker_rate"] == 0.0

    flicker = [
        TranscriptEvent(text="xin chào", is_final=False, timestamp_s=0.5, infer_ms=5.0),
        TranscriptEvent(text="xinh chao ban", is_final=False, timestamp_s=1.0, infer_ms=5.0),
        TranscriptEvent(text="xin chào bạn", is_final=False, timestamp_s=1.5, infer_ms=5.0),
        TranscriptEvent(text="xin chào bạn", is_final=True, timestamp_s=2.0, infer_ms=5.0),
    ]
    res_f = compute_partial_stability(flicker)
    assert int(res_f["revisions"]) == 2
    assert float(res_f["flicker_rate"]) == 1.0


def test_benchmark_suite_manifest_sweep_and_outputs(tmp_path: Path) -> None:
    wav_p = write_wav_pcm16(
        tmp_path / "u1.wav", generate_synthetic_speech_wav(duration_sec=1.6, seed=7), 16000
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"wav": wav_p.name, "ref": "xin chào"}) + "\n",
        encoding="utf-8",
    )
    items = load_manifest_jsonl(manifest)
    assert len(items) == 1 and items[0].wav == wav_p.resolve()

    out_dir = tmp_path / "bench_out"
    plot_p = out_dir / "pareto.png"
    report = run_benchmark_suite(
        backend="track_b",
        model_key="track_b_stateful_onnx",
        manifest_path=manifest,
        chunk_ms_list=[80, 160],
        threads_list=[1],
        concurrency_list=[1, 2],
        output_dir=out_dir,
        plot_path=plot_p,
    )
    assert len(report.results) == 4
    assert (out_dir / "benchmark_results.json").is_file()
    assert (out_dir / "benchmark_report.md").is_file()
    assert plot_p.is_file() and plot_p.stat().st_size > 1000
    for r in report.results:
        assert r.rtf_mean > 0.0
        assert r.throughput_x_realtime > 0.0
        assert r.peak_rss_mib > 0.0


def test_asr_service_http_ws_auth_and_backpressure(tmp_path: Path) -> None:
    wav_p = write_wav_pcm16(
        tmp_path / "s1.wav", generate_synthetic_speech_wav(duration_sec=1.6, seed=11), 16000
    )

    async def _run() -> None:
        backend = TrackBServiceBackend()
        app = create_asr_app(
            backend,
            max_concurrent_streams=1,
            api_key="unit-secret",
            allowed_origins=["http://localhost:3000"],
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        base = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/v1/asr/stream"

        try:
            async with aiohttp.ClientSession() as sess:
                # 1. Public health endpoint works.
                async with sess.get(f"{base}/health") as r:
                    assert r.status == 200
                    body = await r.json()
                    assert body["status"] == "ok" and body["max_concurrent_streams"] == 1

                # 2. Missing Bearer token blocked with 401.
                async with sess.get(f"{base}/v1/models") as r:
                    assert r.status == 401

                # 3. Disallowed Origin blocked with 403.
                async with sess.get(
                    f"{base}/v1/models",
                    headers={
                        "Authorization": "Bearer unit-secret",
                        "Origin": "https://evil.example",
                    },
                ) as r:
                    assert r.status == 403

                # 4. Authorized /v1/models succeeds.
                async with sess.get(
                    f"{base}/v1/models",
                    headers={
                        "Authorization": "Bearer unit-secret",
                        "Origin": "http://localhost:3000",
                    },
                ) as r:
                    assert r.status == 200
                    data = await r.json()
                    assert data["loaded"]["backend"] == "track_b"

                # 5. HTTP 429 backpressure when max_concurrent_streams=1 is saturated.
                async with sess.ws_connect(
                    ws_url, headers={"Authorization": "Bearer unit-secret"}
                ) as ws1:
                    ready = await ws1.receive_json()
                    assert ready["type"] == "ready"
                    async with sess.get(
                        ws_url, headers={"Authorization": "Bearer unit-secret"}
                    ) as r2:
                        assert r2.status == 429
                    await ws1.send_str(json.dumps({"action": "eof"}))
                    await ws1.receive_json()

            # 6. Full HTTP transcribe + WebSocket streaming round-trip.
            http_out = await async_transcribe_wav_http(base, wav_p, api_key="unit-secret")
            assert "summary" in http_out and float(http_out["summary"]["rtf"]) > 0.0  # type: ignore[index]

            ws_evs, ws_sum = await async_stream_wav_ws(
                ws_url, wav_p, chunk_ms=100, api_key="unit-secret"
            )
            assert ws_sum is not None and ws_sum["type"] == "summary"
            assert isinstance(ws_evs, list)
        finally:
            await runner.cleanup()

    asyncio.run(_run())
