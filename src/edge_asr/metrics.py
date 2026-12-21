"""Streaming ASR metrics: RTF, chunk latency percentiles, peak RSS & Vietnamese NFC WER/CER."""

from __future__ import annotations

import re
import resource
import sys
import unicodedata

import numpy as np
from pydantic import BaseModel

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_vietnamese_text(text: str) -> str:
    """Normalize text to Unicode NFC, lowercase, strip punctuation, and collapse whitespace."""
    nfc = unicodedata.normalize("NFC", text).lower()
    no_punct = _PUNCT_RE.sub(" ", nfc)
    return _SPACE_RE.sub(" ", no_punct).strip()


def _edit_distance_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return ``(substitutions, deletions, insertions)`` via classic Levenshtein DP."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match/sub, 1=del, 2=ins
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            sub = dp[i - 1][j - 1] + cost
            dele = dp[i - 1][j] + 1
            ins = dp[i][j - 1] + 1
            if sub <= dele and sub <= ins:
                dp[i][j] = sub
                bt[i][j] = 0
            elif dele <= ins:
                dp[i][j] = dele
                bt[i][j] = 1
            else:
                dp[i][j] = ins
                bt[i][j] = 2

    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif op == 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def compute_wer(reference: str, hypothesis: str) -> dict[str, float | int]:
    """Compute Word Error Rate (WER) after Vietnamese NFC normalization."""
    ref_words = normalize_vietnamese_text(reference).split()
    hyp_words = normalize_vietnamese_text(hypothesis).split()
    if not ref_words:
        err = 0.0 if not hyp_words else 1.0
        return {
            "wer": err,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_words),
            "ref_len": 0,
        }
    subs, dels, ins = _edit_distance_ops(ref_words, hyp_words)
    return {
        "wer": round((subs + dels + ins) / float(len(ref_words)), 5),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_len": len(ref_words),
    }


def compute_cer(reference: str, hypothesis: str) -> dict[str, float | int]:
    """Compute Character Error Rate (CER) after Vietnamese NFC normalization."""
    ref_chars = list(normalize_vietnamese_text(reference).replace(" ", ""))
    hyp_chars = list(normalize_vietnamese_text(hypothesis).replace(" ", ""))
    if not ref_chars:
        err = 0.0 if not hyp_chars else 1.0
        return {
            "cer": err,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_chars),
            "ref_len": 0,
        }
    subs, dels, ins = _edit_distance_ops(ref_chars, hyp_chars)
    return {
        "cer": round((subs + dels + ins) / float(len(ref_chars)), 5),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_len": len(ref_chars),
    }


def get_peak_rss_mib() -> float:
    """Return process peak resident set size in MiB (macOS reports bytes, Linux KiB)."""
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(ru_maxrss / (1024.0 * 1024.0), 2)
    return round(ru_maxrss / 1024.0, 2)


class StreamingBenchmarkSummary(BaseModel):
    audio_duration_s: float
    total_infer_s: float
    rtf: float
    num_chunks: int
    chunk_p50_ms: float
    chunk_p95_ms: float
    chunk_p99_ms: float
    first_token_latency_ms: float | None = None
    endpoint_latency_ms: float | None = None
    peak_rss_mib: float
    flush_infer_ms: float = 0.0


class StreamingLatencyTracker:
    """Accumulates chunk compute timings and emits summary percentiles and RTF."""

    def __init__(self) -> None:
        self.audio_duration_s = 0.0
        self.chunk_ms: list[float] = []
        self.flush_infer_ms = 0.0
        self.first_token_latency_ms: float | None = None
        self.endpoint_latency_ms: float | None = None

    def record_chunk(self, audio_s: float, infer_ms: float) -> None:
        self.audio_duration_s += float(audio_s)
        self.chunk_ms.append(float(infer_ms))

    def record_flush(self, infer_ms: float) -> None:
        """Accumulate tail/VAD flush compute time into total_infer_s and RTF."""
        self.flush_infer_ms += float(infer_ms)

    def mark_first_token(self, latency_ms: float) -> None:
        if self.first_token_latency_ms is None:
            self.first_token_latency_ms = round(float(latency_ms), 2)

    def mark_endpoint(self, latency_ms: float) -> None:
        self.endpoint_latency_ms = round(float(latency_ms), 2)

    def summarize(self) -> StreamingBenchmarkSummary:
        total_infer_s = (sum(self.chunk_ms) + self.flush_infer_ms) / 1000.0
        rtf = total_infer_s / max(self.audio_duration_s, 1e-9)
        arr = np.asarray(self.chunk_ms or [0.0], dtype=np.float64)
        return StreamingBenchmarkSummary(
            audio_duration_s=round(self.audio_duration_s, 3),
            total_infer_s=round(total_infer_s, 4),
            rtf=round(rtf, 5),
            num_chunks=len(self.chunk_ms),
            chunk_p50_ms=round(float(np.percentile(arr, 50)), 3),
            chunk_p95_ms=round(float(np.percentile(arr, 95)), 3),
            chunk_p99_ms=round(float(np.percentile(arr, 99)), 3),
            first_token_latency_ms=self.first_token_latency_ms,
            endpoint_latency_ms=self.endpoint_latency_ms,
            peak_rss_mib=get_peak_rss_mib(),
            flush_infer_ms=round(self.flush_infer_ms, 2),
        )
