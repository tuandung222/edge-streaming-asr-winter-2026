"""Streaming PCM16 ring buffer, WAV I/O, synthetic speech & causal log-Mel Fbank."""

from __future__ import annotations

import time
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np


class PCM16RingBuffer:
    """Fixed-capacity circular float32 audio buffer simulating edge mic callbacks."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self.dropped_samples = 0

    @property
    def available(self) -> int:
        return self._size

    @property
    def free_space(self) -> int:
        return self.capacity - self._size

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._read_pos = 0
        self._write_pos = 0
        self._size = 0
        self.dropped_samples = 0

    def push(self, samples: np.ndarray) -> int:
        """Append mono float32 samples; drop oldest samples on overflow."""
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = data.size
        if n == 0:
            return 0
        if n >= self.capacity:
            self.dropped_samples += self._size + (n - self.capacity)
            self._buf[:] = data[-self.capacity :]
            self._read_pos = 0
            self._write_pos = 0
            self._size = self.capacity
            return self.capacity

        overflow = max(0, self._size + n - self.capacity)
        if overflow > 0:
            self._read_pos = (self._read_pos + overflow) % self.capacity
            self._size -= overflow
            self.dropped_samples += overflow

        first = min(n, self.capacity - self._write_pos)
        self._buf[self._write_pos : self._write_pos + first] = data[:first]
        rem = n - first
        if rem > 0:
            self._buf[:rem] = data[first:]
        self._write_pos = (self._write_pos + n) % self.capacity
        self._size += n
        return n

    def peek(self, count: int) -> np.ndarray:
        """Return up to ``count`` oldest samples without advancing read pointer."""
        if count <= 0 or self._size == 0:
            return np.empty(0, dtype=np.float32)
        n = min(int(count), self._size)
        out = np.empty(n, dtype=np.float32)
        first = min(n, self.capacity - self._read_pos)
        out[:first] = self._buf[self._read_pos : self._read_pos + first]
        rem = n - first
        if rem > 0:
            out[first:] = self._buf[:rem]
        return out

    def pop(self, count: int) -> np.ndarray:
        """Read and remove up to ``count`` oldest samples."""
        out = self.peek(count)
        n = out.size
        if n > 0:
            self._read_pos = (self._read_pos + n) % self.capacity
            self._size -= n
        return out


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Create a triangular HTK Mel filterbank matrix of shape ``[n_mels, n_fft // 2 + 1]``."""
    if f_max is None:
        f_max = sample_rate / 2.0
    mel_points = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    n_freq = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(n_freq, center)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(n_freq, right)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


class StreamingLogMelExtractor:
    """Causal chunk-by-chunk 80-bin log-Mel extractor matching offline prefix exactly."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        preemphasis: float = 0.97,
        eps: float = 1e-6,
    ) -> None:
        if win_length > n_fft:
            raise ValueError("win_length must be <= n_fft")
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.preemphasis = preemphasis
        self.eps = eps
        self._window = np.hanning(win_length).astype(np.float32)
        self._mel_fb = build_mel_filterbank(sample_rate, n_fft, n_mels)
        self._prev_sample = np.float32(0.0)
        self._tail = np.empty(0, dtype=np.float32)

    def reset(self) -> None:
        self._prev_sample = np.float32(0.0)
        self._tail = np.empty(0, dtype=np.float32)

    def accept_waveform(self, samples: np.ndarray) -> np.ndarray:
        """Consume a new chunk of mono float32 PCM and emit completed ``[T, n_mels]`` frames."""
        raw = np.asarray(samples, dtype=np.float32).reshape(-1)
        if raw.size == 0:
            return np.empty((0, self.n_mels), dtype=np.float32)

        # Exact stateful causal preemphasis matching offline extraction.
        emph = np.empty_like(raw)
        emph[0] = raw[0] - self.preemphasis * self._prev_sample
        if raw.size > 1:
            emph[1:] = raw[1:] - self.preemphasis * raw[:-1]
        self._prev_sample = raw[-1]

        work = emph if self._tail.size == 0 else np.concatenate([self._tail, emph])
        if work.size < self.win_length:
            self._tail = work
            return np.empty((0, self.n_mels), dtype=np.float32)

        num_frames = 1 + (work.size - self.win_length) // self.hop_length
        frames = np.empty((num_frames, self.win_length), dtype=np.float32)
        for i in range(num_frames):
            start = i * self.hop_length
            frames[i] = work[start : start + self.win_length] * self._window

        consumed = num_frames * self.hop_length
        self._tail = work[consumed:].copy()

        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        mel = power @ self._mel_fb.T
        return np.log(np.maximum(mel, self.eps)).astype(np.float32)

    def extract_offline(self, samples: np.ndarray) -> np.ndarray:
        """Run full-utterance extraction using a fresh state for exact parity checks."""
        clone = StreamingLogMelExtractor(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            preemphasis=self.preemphasis,
            eps=self.eps,
        )
        return clone.accept_waveform(samples)


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    """Read a mono (or averaged stereo) 16-bit PCM WAV file into float32 ``[-1, 1]``."""
    with wave.open(str(path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sample_rate


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write mono float32 audio in ``[-1, 1]`` as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


def generate_synthetic_speech_wav(
    duration_sec: float = 3.2,
    sample_rate: int = 16000,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic speech-like formant bursts interleaved with silence."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration_sec * sample_rate)
    audio = rng.normal(0.0, 0.0015, size=n_samples).astype(np.float32)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    bursts = [(0.3, 1.1, 180.0), (1.5, 2.3, 210.0), (2.55, 2.95, 165.0)]
    for start_s, end_s, f0 in bursts:
        clamped_end = min(end_s, duration_sec - 0.05)
        if start_s >= duration_sec or clamped_end <= start_s:
            continue
        i0, i1 = int(start_s * sample_rate), int(clamped_end * sample_rate)
        seg_t = t[i0:i1] - start_s
        env = np.hanning(max(1, i1 - i0)).astype(np.float32)
        voiced = (
            0.22 * np.sin(2.0 * np.pi * f0 * seg_t)
            + 0.12 * np.sin(2.0 * np.pi * (2.6 * f0) * seg_t)
            + 0.06 * np.sin(2.0 * np.pi * (4.1 * f0) * seg_t)
        )
        audio[i0:i1] += (voiced * env).astype(np.float32)
    return np.clip(audio, -0.95, 0.95).astype(np.float32)


def iter_audio_chunks(
    samples: np.ndarray,
    chunk_samples: int,
    sample_rate: int = 16000,
    realtime: bool = False,
) -> Iterator[np.ndarray]:
    """Yield consecutive PCM chunks from a 1-D waveform, optionally paced in real time."""
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    chunk_s = chunk_samples / float(sample_rate)
    for start in range(0, arr.size, chunk_samples):
        t0 = time.perf_counter()
        yield arr[start : start + chunk_samples]
        if realtime:
            rem = chunk_s - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
