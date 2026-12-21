"""Track B: Streaming CTC Greedy, Prefix Beam Search & RNN-T Greedy decoders."""

from __future__ import annotations

import math

import numpy as np

DEMO_VOCAB: list[str] = [
    "<blk>",
    " ",
    "a",
    "b",
    "c",
    "d",
    "e",
    "g",
    "h",
    "i",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "x",
    "y",
    "ă",
    "â",
    "đ",
    "ê",
    "ô",
    "ơ",
    "ư",
    "'",
]


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class StreamingCTCGreedyDecoder:
    """Stateful greedy CTC decoder collapsing duplicates across streaming chunk boundaries."""

    def __init__(self, vocab: list[str] | None = None, blank_id: int = 0) -> None:
        self.vocab = vocab or DEMO_VOCAB
        self.blank_id = blank_id
        self.reset()

    def reset(self) -> None:
        self._prev_id = self.blank_id
        self._tokens: list[int] = []

    def decode_chunk(self, logits_chunk: np.ndarray) -> list[int]:
        """Consume ``[T, V]`` or ``[1, T, V]`` logits and return newly emitted token IDs."""
        arr = np.asarray(logits_chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        emitted: list[int] = []
        for tok in np.argmax(arr, axis=-1).tolist():
            if tok != self.blank_id and tok != self._prev_id:
                self._tokens.append(tok)
                emitted.append(tok)
            self._prev_id = tok
        return emitted

    def token_ids(self) -> list[int]:
        return list(self._tokens)

    def text(self) -> str:
        return "".join(self.vocab[i] for i in self._tokens if 0 <= i < len(self.vocab))


class StreamingCTCPrefixBeamDecoder:
    """Log-space stateful CTC prefix beam search decoder for streaming chunks."""

    def __init__(
        self,
        vocab: list[str] | None = None,
        blank_id: int = 0,
        beam_size: int = 4,
    ) -> None:
        self.vocab = vocab or DEMO_VOCAB
        self.blank_id = blank_id
        self.beam_size = max(1, int(beam_size))
        self.reset()

    def reset(self) -> None:
        # Maps prefix tuple -> (log_p_blank, log_p_non_blank).
        self._beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    def decode_chunk(self, logits_chunk: np.ndarray) -> tuple[list[int], str]:
        arr = np.asarray(logits_chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        log_probs = _log_softmax(arr)
        vocab_size = log_probs.shape[1]

        for t in range(log_probs.shape[0]):
            frame = log_probs[t]
            next_beams: dict[tuple[int, ...], list[float]] = {}
            top_k = np.argsort(frame)[-min(vocab_size, max(self.beam_size * 2, 6)) :]

            for prefix, (p_b, p_nb) in self._beams.items():
                p_tot = _log_add(p_b, p_nb)
                # Blank extension keeps prefix unchanged.
                nb_entry = next_beams.setdefault(prefix, [-math.inf, -math.inf])
                nb_entry[0] = _log_add(nb_entry[0], p_tot + float(frame[self.blank_id]))

                last_tok = prefix[-1] if prefix else None
                for c in top_k:
                    ci = int(c)
                    if ci == self.blank_id:
                        continue
                    lp = float(frame[ci])
                    new_prefix = prefix + (ci,)
                    if ci == last_tok:
                        # Repeat without blank stays on same prefix; after blank extends.
                        same = next_beams.setdefault(prefix, [-math.inf, -math.inf])
                        same[1] = _log_add(same[1], p_nb + lp)
                        ext = next_beams.setdefault(new_prefix, [-math.inf, -math.inf])
                        ext[1] = _log_add(ext[1], p_b + lp)
                    else:
                        ext = next_beams.setdefault(new_prefix, [-math.inf, -math.inf])
                        ext[1] = _log_add(ext[1], p_tot + lp)

            pruned = sorted(
                ((k, (v[0], v[1])) for k, v in next_beams.items()),
                key=lambda item: _log_add(item[1][0], item[1][1]),
                reverse=True,
            )[: self.beam_size]
            self._beams = dict(pruned)

        best_prefix = max(self._beams.items(), key=lambda item: _log_add(item[1][0], item[1][1]))[0]
        text = "".join(self.vocab[i] for i in best_prefix if 0 <= i < len(self.vocab))
        return list(best_prefix), text


class StreamingRNNTGreedyDecoder:
    """Reference stateful Transducer (RNN-T) greedy decoder with max_symbols_per_frame."""

    def __init__(
        self,
        vocab: list[str] | None = None,
        blank_id: int = 0,
        max_symbols_per_frame: int = 3,
    ) -> None:
        self.vocab = vocab or DEMO_VOCAB
        self.blank_id = blank_id
        self.max_symbols_per_frame = max(1, int(max_symbols_per_frame))
        self.reset()

    def reset(self) -> None:
        self._tokens: list[int] = []

    def decode_chunk(self, enc_frames: np.ndarray, joiner_fn) -> list[int]:
        """Decode ``[T, D]`` encoder frames using ``joiner_fn(enc_vec, prev_tok) -> logits``."""
        frames = np.asarray(enc_frames, dtype=np.float32)
        if frames.ndim == 3:
            frames = frames[0]
        emitted: list[int] = []
        for t in range(frames.shape[0]):
            for _ in range(self.max_symbols_per_frame):
                prev_tok = self._tokens[-1] if self._tokens else self.blank_id
                logits = np.asarray(joiner_fn(frames[t], prev_tok), dtype=np.float32)
                pred = int(np.argmax(logits))
                if pred == self.blank_id:
                    break
                self._tokens.append(pred)
                emitted.append(pred)
        return emitted

    def token_ids(self) -> list[int]:
        return list(self._tokens)

    def text(self) -> str:
        return "".join(self.vocab[i] for i in self._tokens if 0 <= i < len(self.vocab))
