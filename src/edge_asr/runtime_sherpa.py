"""Track A: Production sherpa-onnx v2.0.4 streaming runner & atomic SHA-256 downloader."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from edge_asr.audio import iter_audio_chunks, read_wav_pcm16
from edge_asr.metrics import StreamingBenchmarkSummary, StreamingLatencyTracker

ModelMode = Literal["vad_segmented", "true_streaming", "vad", "sample"]
TAIL_PADDING_SEC = 1.0  # Trailing silence prevents 640 ms chunk encoders dropping final words.


class ModelSpec(BaseModel):
    key: str
    description: str
    language: str
    mode: ModelMode
    approx_mb: int
    license: str = "Apache-2.0"
    url: str = ""
    sha256: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    file_sha256: dict[str, str] = Field(default_factory=dict)
    archive_type: Literal["tar.bz2", "raw", "hf_files"]
    extracted_dirname: str


_GIPFORMER_HF_BASE = (
    "https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/resolve/main"
)

MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gipformer1.5-68m-vi-streaming-int8": ModelSpec(
        key="gipformer1.5-68m-vi-streaming-int8",
        description=(
            "Vietnamese True-Streaming Zipformer RNN-T 68M INT8 (G-Group AI Lab, 640 ms chunks)"
        ),
        language="vi",
        mode="true_streaming",
        approx_mb=69,
        license="CC BY-NC 4.0",
        files={
            "encoder.int8.onnx": f"{_GIPFORMER_HF_BASE}/encoder.int8.onnx",
            "decoder.int8.onnx": f"{_GIPFORMER_HF_BASE}/decoder.int8.onnx",
            "joiner.int8.onnx": f"{_GIPFORMER_HF_BASE}/joiner.int8.onnx",
            "tokens.txt": f"{_GIPFORMER_HF_BASE}/tokens.txt",
        },
        file_sha256={
            "encoder.int8.onnx": "77f296c1b90146325aa00184898945d67d6482c16d58ceca8f63b9df706607e9",
            "decoder.int8.onnx": "6721f611ac4f95e4420ae274725db5fdf3cac875976fbabc46af3d646a79067e",
            "joiner.int8.onnx": "fa4d84d347d0dc772b9dd040607146e3691d3009ce105cb10341a6571bcdf75a",
            "tokens.txt": "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15",
        },
        archive_type="hf_files",
        extracted_dirname="gipformer1.5-68m-vi-streaming-int8",
    ),
    "vi-zipformer-30m-int8": ModelSpec(
        key="vi-zipformer-30m-int8",
        description="Vietnamese Zipformer-30M RNN-T INT8 (hynt 6000h) paired with Silero VAD v5",
        language="vi",
        mode="vad_segmented",
        approx_mb=32,
        license="Apache-2.0",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2"
        ),
        sha256="da8b637947091829d7ee9eda23da2a4ec7caa399233a3f4e34eb719fb2ea6b9b",
        archive_type="tar.bz2",
        extracted_dirname="sherpa-onnx-zipformer-vi-30M-int8-2026-02-09",
    ),
    "multi-streaming-zipformer": ModelSpec(
        key="multi-streaming-zipformer",
        description="True streaming Zipformer (ar/en/id/ja/ru/th/vi/zh)",
        language="multilingual-vi-en",
        mode="true_streaming",
        approx_mb=247,
        license="Apache-2.0",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10.tar.bz2"
        ),
        archive_type="tar.bz2",
        extracted_dirname="sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10",
    ),
    "en-streaming-zipformer-20m": ModelSpec(
        key="en-streaming-zipformer-20m",
        description="True streaming English Zipformer 20M (mobile build)",
        language="en",
        mode="true_streaming",
        approx_mb=102,
        license="Apache-2.0",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17-mobile.tar.bz2"
        ),
        archive_type="tar.bz2",
        extracted_dirname="sherpa-onnx-streaming-zipformer-en-20M-2023-02-17-mobile",
    ),
    "silero-vad-v5": ModelSpec(
        key="silero-vad-v5",
        description="Silero VAD v5 ONNX for streaming speech segmentation",
        language="any",
        mode="vad",
        approx_mb=2,
        license="MIT",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"
        ),
        sha256="6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
        archive_type="raw",
        extracted_dirname="silero_vad_v5.onnx",
    ),
    "sample-vi-wav": ModelSpec(
        key="sample-vi-wav",
        description="Official k2-fsa Vietnamese sample WAV (16 kHz)",
        language="vi",
        mode="sample",
        approx_mb=1,
        license="Apache-2.0",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vi.wav",
        archive_type="raw",
        extracted_dirname="vi.wav",
    ),
    "gipformer-sample-1": ModelSpec(
        key="gipformer-sample-1",
        description="G-Group AI Lab sample audio1.wav (16 kHz)",
        language="vi",
        mode="sample",
        approx_mb=1,
        license="CC BY-NC 4.0",
        url="https://raw.githubusercontent.com/ggroup-ai-lab/gipformer/main/data/audio1.wav",
        archive_type="raw",
        extracted_dirname="gipformer_audio1.wav",
    ),
    "gipformer-sample-2": ModelSpec(
        key="gipformer-sample-2",
        description="G-Group AI Lab sample audio2.wav (16 kHz)",
        language="vi",
        mode="sample",
        approx_mb=1,
        license="CC BY-NC 4.0",
        url="https://raw.githubusercontent.com/ggroup-ai-lab/gipformer/main/data/audio2.wav",
        archive_type="raw",
        extracted_dirname="gipformer_audio2.wav",
    ),
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest using streaming 64 KB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_tar_bz2(archive_path: Path, target_dir: Path) -> None:
    """Extract .tar.bz2 rejecting absolute paths and path-traversal entries."""
    resolved_target = target_dir.resolve()
    with tarfile.open(archive_path, "r:bz2") as tf:
        for member in tf.getmembers():
            dest = (target_dir / member.name).resolve()
            if not str(dest).startswith(str(resolved_target) + os.sep) and dest != resolved_target:
                raise ValueError(f"Unsafe archive entry rejected: {member.name}")
        tf.extractall(path=target_dir)


def _download_single_atomic(url: str, dest_file: Path, expected_sha256: str | None = None) -> str:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest_file.parent, prefix=f".{dest_file.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_fh:
            with urllib.request.urlopen(url, timeout=180) as resp:
                shutil.copyfileobj(resp, out_fh)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        digest = sha256_file(tmp_path)
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest_file.name}: {digest} != {expected_sha256}"
            )
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest_file)
        return digest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def download_model_atomic(
    model_key: str,
    dest_dir: Path,
    expected_sha256: str | None = None,
) -> tuple[Path, str]:
    """Download a registered model atomically (supports raw, tar.bz2, and hf_files)."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key '{model_key}'. Choose from: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[model_key]
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / spec.extracted_dirname

    effective_sha = expected_sha256 or spec.sha256

    if spec.archive_type == "raw":
        if target.is_file():
            digest = sha256_file(target)
            if effective_sha and digest != effective_sha.lower():
                return target, _download_single_atomic(spec.url, target, effective_sha)
            return target, digest
        return target, _download_single_atomic(spec.url, target, effective_sha)

    if spec.archive_type == "hf_files":
        target.mkdir(parents=True, exist_ok=True)
        digests: list[str] = []
        for filename, file_url in spec.files.items():
            fpath = target / filename
            pinned = spec.file_sha256.get(filename)
            if fpath.is_file():
                digest = sha256_file(fpath)
                if pinned and digest != pinned.lower():
                    digest = _download_single_atomic(file_url, fpath, pinned)
                digests.append(digest)
            else:
                digests.append(_download_single_atomic(file_url, fpath, pinned))
        combined = hashlib.sha256(":".join(digests).encode("utf-8")).hexdigest()
        return target, combined

    # tar.bz2 archive
    if target.is_dir():
        return target, ""
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=f".{model_key}.", suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_fh:
            with urllib.request.urlopen(spec.url, timeout=180) as resp:
                shutil.copyfileobj(resp, out_fh)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        digest = sha256_file(tmp_path)
        if effective_sha and digest != effective_sha.lower():
            raise ValueError(f"SHA-256 mismatch for {model_key}: {digest} != {effective_sha}")
        with tempfile.TemporaryDirectory(dir=dest_dir) as extract_tmp:
            ext_root = Path(extract_tmp)
            _safe_extract_tar_bz2(tmp_path, ext_root)
            extracted = ext_root / spec.extracted_dirname
            if not extracted.exists():
                dirs = [p for p in ext_root.iterdir() if p.is_dir()]
                if len(dirs) != 1:
                    raise FileNotFoundError(f"Unexpected archive layout inside {spec.url}")
                extracted = dirs[0]
            if target.exists():
                shutil.rmtree(target)
            os.replace(extracted, target)
        tmp_path.unlink(missing_ok=True)
        return target, digest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _pick_onnx(model_dir: Path, prefix: str) -> Path:
    int8 = sorted(model_dir.glob(f"{prefix}*.int8.onnx"))
    if int8:
        return int8[0]
    fp = sorted(model_dir.glob(f"{prefix}*.onnx"))
    if fp:
        return fp[0]
    raise FileNotFoundError(f"Missing {prefix}*.onnx in {model_dir}")


def _accept_waveform_compat(stream: object, sample_rate: int, chunk: np.ndarray) -> None:
    """Pass contiguous float32 ndarray directly; fall back to list for older bindings."""
    arr = np.ascontiguousarray(chunk, dtype=np.float32)
    try:
        stream.accept_waveform(sample_rate, arr)  # type: ignore[attr-defined]
    except TypeError:
        stream.accept_waveform(sample_rate, arr.tolist())  # type: ignore[attr-defined]


class TranscriptEvent(BaseModel):
    text: str
    is_final: bool
    timestamp_s: float
    infer_ms: float


class SherpaStreamingAsrRunner:
    """Unified runner for true-streaming (incl. Gipformer 1.5) & VAD-segmented sherpa-onnx ASR."""

    def __init__(
        self,
        model_key: str,
        models_dir: Path,
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
        vad_model_path: Path | None = None,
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
        self.spec = MODEL_REGISTRY[model_key]
        self.model_dir = models_dir / self.spec.extracted_dirname
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Model dir missing: {self.model_dir}. Download with: edge-asr download {model_key}"
            )
        self.encoder = _pick_onnx(self.model_dir, "encoder")
        self.decoder = _pick_onnx(self.model_dir, "decoder")
        self.joiner = _pick_onnx(self.model_dir, "joiner")
        self.tokens = self.model_dir / "tokens.txt"
        self.num_threads = num_threads
        self.decoding_method = decoding_method

        if self.spec.mode == "true_streaming":
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(self.tokens),
                encoder=str(self.encoder),
                decoder=str(self.decoder),
                joiner=str(self.joiner),
                num_threads=num_threads,
                sample_rate=16000,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=2.4,
                rule2_min_trailing_silence=1.2,
                rule3_min_utterance_length=20.0,
                decoding_method=decoding_method,
            )
            self._vad = None
        elif self.spec.mode == "vad_segmented":
            vad_fallback = models_dir / MODEL_REGISTRY["silero-vad-v5"].extracted_dirname
            vad_path = vad_model_path or vad_fallback
            if not vad_path.is_file():
                raise FileNotFoundError(
                    f"Silero VAD missing at {vad_path}. Run: edge-asr download silero-vad-v5"
                )
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                tokens=str(self.tokens),
                encoder=str(self.encoder),
                decoder=str(self.decoder),
                joiner=str(self.joiner),
                num_threads=num_threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method=decoding_method,
            )
            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = str(vad_path)
            vad_cfg.silero_vad.threshold = 0.5
            vad_cfg.silero_vad.min_silence_duration = 0.35
            vad_cfg.silero_vad.min_speech_duration = 0.25
            vad_cfg.silero_vad.max_speech_duration = 10.0
            vad_cfg.sample_rate = 16000
            self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        else:
            raise ValueError(f"Model '{model_key}' is not an ASR model (mode={self.spec.mode})")

    def stream_samples(
        self,
        chunks: Iterator[np.ndarray],
        sample_rate: int = 16000,
    ) -> tuple[list[TranscriptEvent], StreamingBenchmarkSummary]:
        events: list[TranscriptEvent] = []
        tracker = StreamingLatencyTracker()
        t_cursor_s = 0.0

        if self.spec.mode == "true_streaming":
            stream = self._recognizer.create_stream()
            last_text = ""
            for chunk in chunks:
                t0 = time.perf_counter()
                _accept_waveform_compat(stream, sample_rate, chunk)
                while self._recognizer.is_ready(stream):
                    self._recognizer.decode_stream(stream)
                text = self._recognizer.get_result(stream).strip()
                is_ep = self._recognizer.is_endpoint(stream)
                infer_ms = (time.perf_counter() - t0) * 1e3
                audio_s = chunk.size / float(sample_rate)
                t_cursor_s += audio_s
                tracker.record_chunk(audio_s, infer_ms)
                if text and not last_text:
                    tracker.mark_first_token(t_cursor_s * 1000.0 + infer_ms)
                if text and text != last_text:
                    events.append(
                        TranscriptEvent(
                            text=text,
                            is_final=bool(is_ep),
                            timestamp_s=round(t_cursor_s, 3),
                            infer_ms=round(infer_ms, 2),
                        )
                    )
                    last_text = text
                if is_ep:
                    tracker.mark_endpoint(infer_ms)
                    self._recognizer.reset(stream)
                    last_text = ""

            # Append 1.0s tail silence so 640 ms chunk encoders (e.g., Gipformer) flush final words.
            tail_silence = np.zeros(int(sample_rate * TAIL_PADDING_SEC), dtype=np.float32)
            t0 = time.perf_counter()
            _accept_waveform_compat(stream, sample_rate, tail_silence)
            stream.input_finished()
            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)
            tail = self._recognizer.get_result(stream).strip()
            infer_ms = (time.perf_counter() - t0) * 1e3
            tracker.record_flush(infer_ms)
            if tail:
                tracker.mark_endpoint(infer_ms)
                events.append(
                    TranscriptEvent(
                        text=tail,
                        is_final=True,
                        timestamp_s=round(t_cursor_s, 3),
                        infer_ms=round(infer_ms, 2),
                    )
                )
        else:
            assert self._vad is not None
            self._vad.reset()
            for chunk in chunks:
                t0 = time.perf_counter()
                self._vad.accept_waveform(np.ascontiguousarray(chunk, dtype=np.float32).tolist())
                emitted_texts: list[str] = []
                while not self._vad.empty():
                    seg = self._vad.front
                    stream = self._recognizer.create_stream()
                    _accept_waveform_compat(stream, sample_rate, np.asarray(seg.samples))
                    self._recognizer.decode_stream(stream)
                    text = stream.result.text.strip()
                    if text:
                        emitted_texts.append(text)
                    self._vad.pop()
                infer_ms = (time.perf_counter() - t0) * 1e3
                audio_s = chunk.size / float(sample_rate)
                t_cursor_s += audio_s
                tracker.record_chunk(audio_s, infer_ms)
                for txt in emitted_texts:
                    tracker.mark_first_token(t_cursor_s * 1000.0 + infer_ms)
                    tracker.mark_endpoint(infer_ms)
                    events.append(
                        TranscriptEvent(
                            text=txt,
                            is_final=True,
                            timestamp_s=round(t_cursor_s, 3),
                            infer_ms=round(infer_ms, 2),
                        )
                    )
            self._vad.flush()
            while not self._vad.empty():
                seg = self._vad.front
                t0 = time.perf_counter()
                stream = self._recognizer.create_stream()
                _accept_waveform_compat(stream, sample_rate, np.asarray(seg.samples))
                self._recognizer.decode_stream(stream)
                text = stream.result.text.strip()
                infer_ms = (time.perf_counter() - t0) * 1e3
                tracker.record_flush(infer_ms)
                self._vad.pop()
                if text:
                    tracker.mark_first_token(t_cursor_s * 1000.0 + infer_ms)
                    tracker.mark_endpoint(infer_ms)
                    events.append(
                        TranscriptEvent(
                            text=text,
                            is_final=True,
                            timestamp_s=round(t_cursor_s, 3),
                            infer_ms=round(infer_ms, 2),
                        )
                    )
        return events, tracker.summarize()

    def stream_wav_file(
        self,
        wav_path: Path,
        chunk_ms: int = 100,
        realtime: bool = False,
    ) -> tuple[list[TranscriptEvent], StreamingBenchmarkSummary]:
        samples, sr = read_wav_pcm16(wav_path)
        if sr != 16000:
            raise ValueError(f"Expected 16 kHz WAV, got {sr} Hz")
        chunk_samples = int(sr * chunk_ms / 1000)
        return self.stream_samples(
            iter_audio_chunks(samples, chunk_samples, sample_rate=sr, realtime=realtime), sr
        )

    def stream_microphone(
        self,
        chunk_ms: int = 100,
        max_seconds: float = 20.0,
    ) -> tuple[list[TranscriptEvent], StreamingBenchmarkSummary]:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is not installed. Run with: "
                "uv run --with sherpa-onnx --with sherpa-onnx-core --with sounddevice ..."
            ) from exc

        sr = 16000
        chunk_samples = int(sr * chunk_ms / 1000)
        total_chunks = max(1, int(max_seconds * 1000 / chunk_ms))

        def _mic_gen() -> Iterator[np.ndarray]:
            with sd.InputStream(channels=1, dtype="float32", samplerate=sr) as inp:
                for _ in range(total_chunks):
                    data, _ = inp.read(chunk_samples)
                    yield np.asarray(data[:, 0], dtype=np.float32)

        return self.stream_samples(_mic_gen(), sr)
