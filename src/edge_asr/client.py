"""Python client SDK for the local Edge Streaming ASR Service (WebSocket & HTTP)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiohttp
import numpy as np

from edge_asr.audio import iter_audio_chunks, read_wav_pcm16


def _auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def async_stream_wav_ws(
    ws_url: str,
    wav_path: Path,
    *,
    chunk_ms: int = 100,
    api_key: str | None = None,
    realtime: bool = False,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    """Stream a 16 kHz PCM16 WAV file over WebSocket and return ``(events, summary_msg)``."""
    samples, sr = read_wav_pcm16(wav_path)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV, got {sr} Hz")
    chunk_samples = max(160, int(sr * chunk_ms / 1000))
    events: list[dict[str, object]] = []
    summary_msg: dict[str, object] | None = None

    async with aiohttp.ClientSession(headers=_auth_headers(api_key)) as session:
        async with session.ws_connect(ws_url) as ws:
            ready = await ws.receive_json()
            if ready.get("type") != "ready":
                raise RuntimeError(f"Unexpected server handshake: {ready}")

            async def _send() -> None:
                for chunk in iter_audio_chunks(
                    samples, chunk_samples, sample_rate=sr, realtime=realtime
                ):
                    pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                    await ws.send_bytes(pcm16)
                    await asyncio.sleep(0)
                await ws.send_str(json.dumps({"action": "eof"}))

            async def _recv() -> None:
                nonlocal summary_msg
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("type") in {"partial", "final"}:
                            events.append(data)
                        elif data.get("type") == "summary":
                            summary_msg = data
                            break

            await asyncio.gather(_send(), _recv())
    return events, summary_msg


def stream_wav_ws(
    ws_url: str,
    wav_path: Path,
    *,
    chunk_ms: int = 100,
    api_key: str | None = None,
    realtime: bool = False,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    """Synchronous wrapper around :func:`async_stream_wav_ws`."""
    return asyncio.run(
        async_stream_wav_ws(ws_url, wav_path, chunk_ms=chunk_ms, api_key=api_key, realtime=realtime)
    )


async def async_transcribe_wav_http(
    base_url: str,
    wav_path: Path,
    *,
    api_key: str | None = None,
) -> dict[str, object]:
    """Upload a 16 kHz mono PCM16 WAV file to ``POST /v1/asr/transcribe``."""
    url = base_url.rstrip("/") + "/v1/asr/transcribe"
    raw = wav_path.read_bytes()
    async with aiohttp.ClientSession(headers=_auth_headers(api_key)) as session:
        async with session.post(url, data=raw, headers={"Content-Type": "audio/wav"}) as resp:
            payload = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}: {payload}")
            return payload


def transcribe_wav_http(
    base_url: str,
    wav_path: Path,
    *,
    api_key: str | None = None,
) -> dict[str, object]:
    """Synchronous wrapper around :func:`async_transcribe_wav_http`."""
    return asyncio.run(async_transcribe_wav_http(base_url, wav_path, api_key=api_key))
