"""Streaming VAD (Energy + Silero ONNX v4/v5) and Kaldi/Sherpa Rules 1/2/3 endpointing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class SpeechSegment:
    start_sample: int
    end_sample: int
    samples: np.ndarray


class EnergyVad:
    """Lightweight deterministic energy-based streaming VAD (zero external dependencies)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        threshold_db: float = -35.0,
        min_speech_ms: int = 160,
        min_silence_ms: int = 320,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.threshold_db = threshold_db
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.min_silence_frames = max(1, min_silence_ms // frame_ms)
        self._sample_cursor = 0
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._seg_start = 0
        self._buf: list[np.ndarray] = []

    def reset(self) -> None:
        self._sample_cursor = 0
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._seg_start = 0
        self._buf.clear()

    def is_speech_frame(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)) + 1e-12))
        db = 20.0 * np.log10(rms + 1e-12)
        return bool(db >= self.threshold_db)

    def accept_waveform(self, samples: np.ndarray) -> list[SpeechSegment]:
        """Feed PCM samples and return any speech segments closed by trailing silence."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        emitted: list[SpeechSegment] = []
        offset = 0
        while offset + self.frame_samples <= arr.size:
            frame = arr[offset : offset + self.frame_samples]
            speech = self.is_speech_frame(frame)
            if not self._in_speech:
                if speech:
                    self._in_speech = True
                    self._seg_start = self._sample_cursor
                    self._speech_frames = 1
                    self._silence_frames = 0
                    self._buf = [frame.copy()]
            else:
                self._buf.append(frame.copy())
                if speech:
                    self._speech_frames += 1
                    self._silence_frames = 0
                else:
                    self._silence_frames += 1
                    if self._silence_frames >= self.min_silence_frames:
                        if self._speech_frames >= self.min_speech_frames:
                            seg_audio = np.concatenate(self._buf)
                            emitted.append(
                                SpeechSegment(
                                    start_sample=self._seg_start,
                                    end_sample=self._sample_cursor + self.frame_samples,
                                    samples=seg_audio,
                                )
                            )
                        self._in_speech = False
                        self._speech_frames = 0
                        self._silence_frames = 0
                        self._buf.clear()
            self._sample_cursor += self.frame_samples
            offset += self.frame_samples
        return emitted

    def flush(self) -> list[SpeechSegment]:
        """Emit any trailing active speech segment at end-of-stream."""
        if self._in_speech and self._speech_frames >= self.min_speech_frames and self._buf:
            seg = SpeechSegment(
                start_sample=self._seg_start,
                end_sample=self._sample_cursor,
                samples=np.concatenate(self._buf),
            )
            self._in_speech = False
            self._speech_frames = 0
            self._silence_frames = 0
            self._buf.clear()
            return [seg]
        self._buf.clear()
        self._in_speech = False
        return []


@dataclass(frozen=True)
class EndpointConfig:
    """Kaldi / sherpa-onnx compatible 3-rule streaming endpointing policy."""

    rule1_min_trailing_silence_s: float = 2.4  # Silence even before any speech decoded.
    rule2_min_trailing_silence_s: float = 1.4  # Silence after decoding non-empty speech.
    rule3_max_utterance_s: float = 20.0  # Force split long continuous speech.


class StreamingEndpointDetector:
    """Stateful endpoint detector enforcing Rules 1, 2, and 3."""

    def __init__(self, config: EndpointConfig | None = None) -> None:
        self.config = config or EndpointConfig()
        self.utterance_duration_s = 0.0
        self.trailing_silence_s = 0.0

    def reset(self) -> None:
        self.utterance_duration_s = 0.0
        self.trailing_silence_s = 0.0

    def update(
        self,
        decoded_non_empty: bool,
        is_silence: bool,
        duration_s: float,
    ) -> tuple[bool, str | None]:
        """Advance state by ``duration_s`` and return ``(is_endpoint, rule_name)``."""
        if duration_s < 0:
            raise ValueError("duration_s must be non-negative")
        self.utterance_duration_s += duration_s
        self.trailing_silence_s = self.trailing_silence_s + duration_s if is_silence else 0.0

        if self.utterance_duration_s >= self.config.rule3_max_utterance_s:
            return True, "rule3_max_utterance"
        if (
            decoded_non_empty
            and self.trailing_silence_s >= self.config.rule2_min_trailing_silence_s
        ):
            return True, "rule2_trailing_silence_after_speech"
        if self.trailing_silence_s >= self.config.rule1_min_trailing_silence_s:
            return True, "rule1_long_silence"
        return False, None


class SileroVadOnnx:
    """ONNX Runtime wrapper auto-detecting Silero VAD v4 (h/c) vs v5 (state) signatures."""

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.5,
        sample_rate: int = 16000,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self._sess = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.window_samples = 512 if sample_rate == 16000 else 256
        input_names = {inp.name for inp in self._sess.get_inputs()}
        self._is_v5 = "state" in input_names
        self.reset()

    def reset(self) -> None:
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def prob(self, chunk: np.ndarray) -> float:
        """Return speech probability for a single ``window_samples`` float32 PCM chunk."""
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size != self.window_samples:
            padded = np.zeros(self.window_samples, dtype=np.float32)
            n = min(x.size, self.window_samples)
            padded[:n] = x[:n]
            x = padded
        x = x.reshape(1, -1)
        sr = np.array(self.sample_rate, dtype=np.int64)
        if self._is_v5:
            out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": sr})
        else:
            out, self._h, self._c = self._sess.run(
                None, {"input": x, "sr": sr, "h": self._h, "c": self._c}
            )
        return float(np.asarray(out).reshape(-1)[0])

    def is_speech(self, chunk: np.ndarray) -> bool:
        return self.prob(chunk) >= self.threshold
