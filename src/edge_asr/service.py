"""Local Streaming ASR Service (WebSocket + HTTP) for multi-app integration.

Design principles:
  - Load model weights ONCE in RAM (shared Recognizer / ONNX session).
  - Isolate per-client state (`OnlineStream` / caches / decoder / VAD) per connection.
  - Enforce `max_concurrent_streams` backpressure (HTTP 429 when saturated).
  - Bind to `127.0.0.1` by default with optional Bearer token & Origin allowlist.
"""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import time
import wave
from pathlib import Path
from typing import Protocol

import numpy as np
from aiohttp import WSMsgType, web

from edge_asr.audio import StreamingLogMelExtractor, iter_audio_chunks
from edge_asr.benchmark import compute_partial_stability
from edge_asr.decoders import StreamingCTCGreedyDecoder
from edge_asr.metrics import StreamingLatencyTracker, get_peak_rss_mib
from edge_asr.runtime_sherpa import (
    MODEL_REGISTRY,
    TAIL_PADDING_SEC,
    TranscriptEvent,
    _accept_waveform_compat,
    _pick_onnx,
)
from edge_asr.streaming_model import (
    StatefulOnnxStreamingEngine,
    StreamingModelConfig,
    build_stateful_streaming_asr_onnx,
)


class AsrStreamSession(Protocol):
    """Per-connection isolated streaming ASR state."""

    def accept_pcm(self, samples: np.ndarray) -> list[TranscriptEvent]: ...
    def finish(self) -> tuple[list[TranscriptEvent], dict[str, object]]: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class AsrServiceBackend(Protocol):
    backend_name: str
    model_key: str

    def create_session(self) -> AsrStreamSession: ...


class _TrackBSession:
    def __init__(
        self, onnx_path: Path, cfg: StreamingModelConfig, sample_rate: int = 16000
    ) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.extractor = StreamingLogMelExtractor(sample_rate=sample_rate, n_mels=cfg.feat_dim)
        self.engine = StatefulOnnxStreamingEngine(onnx_path, cfg=cfg, intra_op_num_threads=1)
        self.decoder = StreamingCTCGreedyDecoder()
        self.tracker = StreamingLatencyTracker()
        self.events: list[TranscriptEvent] = []
        self.cursor_s = 0.0
        self.last_text = ""

    def accept_pcm(self, samples: np.ndarray) -> list[TranscriptEvent]:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        t0 = time.perf_counter()
        feats = self.extractor.accept_waveform(arr)
        if feats.shape[0] > 0:
            logits, _ = self.engine.step(feats)
            self.decoder.decode_chunk(logits)
        infer_ms = (time.perf_counter() - t0) * 1e3
        audio_s = arr.size / float(self.sample_rate)
        self.cursor_s += audio_s
        self.tracker.record_chunk(audio_s, infer_ms)
        txt = self.decoder.text().strip()
        emitted: list[TranscriptEvent] = []
        if txt and not self.last_text:
            self.tracker.mark_first_token(self.cursor_s * 1000.0 + infer_ms)
        if txt and txt != self.last_text:
            ev = TranscriptEvent(
                text=txt,
                is_final=False,
                timestamp_s=round(self.cursor_s, 3),
                infer_ms=round(infer_ms, 2),
            )
            emitted.append(ev)
            self.events.append(ev)
            self.last_text = txt
        return emitted

    def finish(self) -> tuple[list[TranscriptEvent], dict[str, object]]:
        t0 = time.perf_counter()
        tail_feats = self.extractor.accept_waveform(np.zeros(400, dtype=np.float32))
        if tail_feats.shape[0] > 0:
            logits, _ = self.engine.step(tail_feats)
            self.decoder.decode_chunk(logits)
        flush_ms = (time.perf_counter() - t0) * 1e3
        self.tracker.record_flush(flush_ms)
        final_txt = self.decoder.text().strip()
        emitted: list[TranscriptEvent] = []
        if final_txt:
            self.tracker.mark_endpoint(flush_ms)
            ev = TranscriptEvent(
                text=final_txt,
                is_final=True,
                timestamp_s=round(self.cursor_s, 3),
                infer_ms=round(flush_ms, 2),
            )
            emitted.append(ev)
            self.events.append(ev)
        summary = self.tracker.summarize().model_dump()
        stability = compute_partial_stability(self.events)
        return emitted, {"summary": summary, "stability": stability}

    def reset(self) -> None:
        self.extractor.reset()
        self.engine.reset()
        self.decoder.reset()
        self.tracker = StreamingLatencyTracker()
        self.events.clear()
        self.cursor_s = 0.0
        self.last_text = ""

    def close(self) -> None:
        return None


class TrackBServiceBackend:
    """Offline/CI-safe backend sharing one Track B stateful ONNX model across sessions."""

    def __init__(self) -> None:
        self.backend_name = "track_b"
        self.model_key = "track_b_stateful_onnx"
        self._cfg = StreamingModelConfig()
        self._tmp = tempfile.TemporaryDirectory()
        self._onnx_path = Path(self._tmp.name) / "service_track_b.onnx"
        build_stateful_streaming_asr_onnx(self._onnx_path, cfg=self._cfg, seed=42)

    def create_session(self) -> AsrStreamSession:
        return _TrackBSession(self._onnx_path, self._cfg)


class _SherpaOnlineSession:
    def __init__(self, recognizer: object, sample_rate: int = 16000) -> None:
        self._recognizer = recognizer
        self._sample_rate = sample_rate
        self._stream = recognizer.create_stream()  # type: ignore[attr-defined]
        self._tracker = StreamingLatencyTracker()
        self._events: list[TranscriptEvent] = []
        self._cursor_s = 0.0
        self._last_text = ""

    def accept_pcm(self, samples: np.ndarray) -> list[TranscriptEvent]:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return []
        t0 = time.perf_counter()
        _accept_waveform_compat(self._stream, self._sample_rate, arr)
        while self._recognizer.is_ready(self._stream):  # type: ignore[attr-defined]
            self._recognizer.decode_stream(self._stream)  # type: ignore[attr-defined]
        text = self._recognizer.get_result(self._stream).strip()  # type: ignore[attr-defined]
        is_ep = bool(self._recognizer.is_endpoint(self._stream))  # type: ignore[attr-defined]
        infer_ms = (time.perf_counter() - t0) * 1e3
        audio_s = arr.size / float(self._sample_rate)
        self._cursor_s += audio_s
        self._tracker.record_chunk(audio_s, infer_ms)
        emitted: list[TranscriptEvent] = []
        if text and not self._last_text:
            self._tracker.mark_first_token(self._cursor_s * 1000.0 + infer_ms)
        if text and (text != self._last_text or is_ep):
            ev = TranscriptEvent(
                text=text,
                is_final=is_ep,
                timestamp_s=round(self._cursor_s, 3),
                infer_ms=round(infer_ms, 2),
            )
            emitted.append(ev)
            self._events.append(ev)
            self._last_text = text
        if is_ep:
            self._tracker.mark_endpoint(infer_ms)
            self._recognizer.reset(self._stream)  # type: ignore[attr-defined]
            self._last_text = ""
        return emitted

    def finish(self) -> tuple[list[TranscriptEvent], dict[str, object]]:
        tail = np.zeros(int(self._sample_rate * TAIL_PADDING_SEC), dtype=np.float32)
        t0 = time.perf_counter()
        _accept_waveform_compat(self._stream, self._sample_rate, tail)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):  # type: ignore[attr-defined]
            self._recognizer.decode_stream(self._stream)  # type: ignore[attr-defined]
        tail_txt = self._recognizer.get_result(self._stream).strip()  # type: ignore[attr-defined]
        flush_ms = (time.perf_counter() - t0) * 1e3
        self._tracker.record_flush(flush_ms)
        emitted: list[TranscriptEvent] = []
        if tail_txt:
            self._tracker.mark_endpoint(flush_ms)
            ev = TranscriptEvent(
                text=tail_txt,
                is_final=True,
                timestamp_s=round(self._cursor_s, 3),
                infer_ms=round(flush_ms, 2),
            )
            emitted.append(ev)
            self._events.append(ev)
        return emitted, {
            "summary": self._tracker.summarize().model_dump(),
            "stability": compute_partial_stability(self._events),
        }

    def reset(self) -> None:
        self._recognizer.reset(self._stream)  # type: ignore[attr-defined]
        self._tracker = StreamingLatencyTracker()
        self._events.clear()
        self._cursor_s = 0.0
        self._last_text = ""

    def close(self) -> None:
        self._stream = None


class SherpaServiceBackend:
    """Production sherpa-onnx backend sharing ONE OnlineRecognizer across all clients."""

    def __init__(
        self,
        model_key: str,
        models_dir: Path,
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
    ) -> None:
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed. Run with: "
                "uv run --with sherpa-onnx --with sherpa-onnx-core ..."
            ) from exc

        if model_key not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model '{model_key}'")
        spec = MODEL_REGISTRY[model_key]
        if spec.mode != "true_streaming":
            raise ValueError(
                f"SherpaServiceBackend requires true_streaming model, got {spec.mode} ({model_key})"
            )
        model_dir = models_dir / spec.extracted_dirname
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Model dir missing: {model_dir}. Download with: edge-asr download {model_key}"
            )
        self.backend_name = "sherpa"
        self.model_key = model_key
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(_pick_onnx(model_dir, "encoder")),
            decoder=str(_pick_onnx(model_dir, "decoder")),
            joiner=str(_pick_onnx(model_dir, "joiner")),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=1.2,
            rule3_min_utterance_length=20.0,
            decoding_method=decoding_method,
        )

    def create_session(self) -> AsrStreamSession:
        return _SherpaOnlineSession(self._recognizer)


def _decode_wav_bytes_pcm16(raw_wav: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(raw_wav), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        data = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sw}")
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch).mean(axis=1)
    return samples, sr


def _check_security(
    request: web.Request,
    api_key: str | None,
    allowed_origins: set[str] | None,
) -> web.Response | None:
    if allowed_origins is not None:
        origin = request.headers.get("Origin")
        if origin is not None and origin not in allowed_origins:
            return web.json_response({"error": "origin_not_allowed"}, status=403)
    if api_key:
        auth = request.headers.get("Authorization", "")
        token_q = request.query.get("token", "")
        expected = f"Bearer {api_key}"
        if auth != expected and token_q != api_key:
            return web.json_response({"error": "unauthorized"}, status=401)
    return None


def create_asr_app(
    backend: AsrServiceBackend,
    *,
    max_concurrent_streams: int = 4,
    api_key: str | None = None,
    allowed_origins: list[str] | None = None,
) -> web.Application:
    """Build an aiohttp app exposing /health, /v1/models, /v1/asr/transcribe & /v1/asr/stream."""
    started_at = time.monotonic()
    origin_set = set(allowed_origins) if allowed_origins else None
    state: dict[str, int] = {"active_streams": 0}
    app = web.Application(client_max_size=32 * 1024 * 1024)

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "backend": backend.backend_name,
                "model_key": backend.model_key,
                "active_streams": state["active_streams"],
                "max_concurrent_streams": max_concurrent_streams,
                "peak_rss_mib": get_peak_rss_mib(),
                "uptime_s": round(time.monotonic() - started_at, 2),
            }
        )

    async def handle_models(request: web.Request) -> web.Response:
        err = _check_security(request, api_key, origin_set)
        if err is not None:
            return err
        return web.json_response(
            {
                "loaded": {"backend": backend.backend_name, "model_key": backend.model_key},
                "registry": [
                    {
                        "key": sp.key,
                        "mode": sp.mode,
                        "language": sp.language,
                        "approx_mb": sp.approx_mb,
                        "license": sp.license,
                    }
                    for sp in MODEL_REGISTRY.values()
                ],
            }
        )

    async def handle_transcribe(request: web.Request) -> web.Response:
        err = _check_security(request, api_key, origin_set)
        if err is not None:
            return err
        raw = await request.read()
        try:
            samples, sr = _decode_wav_bytes_pcm16(raw)
        except Exception as exc:
            return web.json_response({"error": f"invalid_wav: {exc}"}, status=400)
        if sr != 16000:
            return web.json_response({"error": f"expected_16khz_got_{sr}"}, status=400)
        if state["active_streams"] >= max_concurrent_streams:
            return web.json_response({"error": "too_many_concurrent_streams"}, status=429)

        state["active_streams"] += 1
        session = backend.create_session()
        try:

            def _run_all() -> tuple[list[TranscriptEvent], dict[str, object]]:
                all_evs: list[TranscriptEvent] = []
                for chunk in iter_audio_chunks(samples, 1600, sample_rate=16000):
                    all_evs.extend(session.accept_pcm(chunk))
                fin_evs, meta = session.finish()
                all_evs.extend(fin_evs)
                return all_evs, meta

            all_evs, meta = await asyncio.to_thread(_run_all)
            final_text = " ".join(e.text for e in all_evs if e.is_final).strip()
            return web.json_response(
                {
                    "text": final_text,
                    "events": [e.model_dump() for e in all_evs],
                    "summary": meta["summary"],
                    "stability": meta["stability"],
                }
            )
        finally:
            session.close()
            state["active_streams"] -= 1

    async def handle_ws_stream(request: web.Request) -> web.StreamResponse:
        err = _check_security(request, api_key, origin_set)
        if err is not None:
            return err
        if state["active_streams"] >= max_concurrent_streams:
            return web.json_response({"error": "too_many_concurrent_streams"}, status=429)

        ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)
        state["active_streams"] += 1
        session = backend.create_session()
        try:
            await ws.send_json(
                {
                    "type": "ready",
                    "backend": backend.backend_name,
                    "model_key": backend.model_key,
                    "sample_rate": 16000,
                    "format": "pcm_s16le_mono",
                }
            )
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if len(msg.data) % 2 != 0:
                        await ws.send_json({"type": "error", "error": "unaligned_pcm16_bytes"})
                        continue
                    pcm = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
                    emitted = await asyncio.to_thread(session.accept_pcm, pcm)
                    for ev in emitted:
                        await ws.send_json(
                            {
                                "type": "final" if ev.is_final else "partial",
                                "text": ev.text,
                                "timestamp_s": ev.timestamp_s,
                                "infer_ms": ev.infer_ms,
                            }
                        )
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except json.JSONDecodeError:
                        await ws.send_json({"type": "error", "error": "invalid_json"})
                        continue
                    action = payload.get("action")
                    if action == "eof":
                        fin_evs, meta = await asyncio.to_thread(session.finish)
                        for ev in fin_evs:
                            await ws.send_json(
                                {
                                    "type": "final",
                                    "text": ev.text,
                                    "timestamp_s": ev.timestamp_s,
                                    "infer_ms": ev.infer_ms,
                                }
                            )
                        await ws.send_json(
                            {
                                "type": "summary",
                                "summary": meta["summary"],
                                "stability": meta["stability"],
                            }
                        )
                        await ws.close()
                        break
                    if action == "reset":
                        await asyncio.to_thread(session.reset)
                        await ws.send_json({"type": "reset_ok"})
        finally:
            session.close()
            state["active_streams"] -= 1
        return ws

    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/asr/transcribe", handle_transcribe)
    app.router.add_get("/v1/asr/stream", handle_ws_stream)
    return app


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    backend_name: str = "track_b",
    model_key: str = "gipformer1.5-68m-vi-streaming-int8",
    models_dir: Path | None = None,
    num_threads: int = 2,
    decoding_method: str = "greedy_search",
    max_concurrent_streams: int = 4,
    api_key: str | None = None,
    allowed_origins: list[str] | None = None,
) -> None:
    """Start the local Streaming ASR WebSocket + HTTP service."""
    if backend_name == "sherpa":
        if models_dir is None:
            raise ValueError("models_dir is required for backend='sherpa'")
        backend: AsrServiceBackend = SherpaServiceBackend(
            model_key=model_key,
            models_dir=models_dir,
            num_threads=num_threads,
            decoding_method=decoding_method,
        )
    else:
        backend = TrackBServiceBackend()

    app = create_asr_app(
        backend,
        max_concurrent_streams=max_concurrent_streams,
        api_key=api_key,
        allowed_origins=allowed_origins,
    )
    print(
        f"Starting Edge Streaming ASR Service on http://{host}:{port} "
        f"(ws://{host}:{port}/v1/asr/stream | backend={backend.backend_name} | "
        f"model={backend.model_key} | max_streams={max_concurrent_streams})"
    )
    web.run_app(app, host=host, port=port, print=None)
