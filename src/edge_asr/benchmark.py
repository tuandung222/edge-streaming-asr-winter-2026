"""Production Streaming ASR Benchmark Harness (Track A sherpa-onnx & Track B offline).

Measures:
  - Cold-start model load time (`load_ms`)
  - Corpus WER / CER (Vietnamese NFC, with total S/D/I)
  - Partial caption stability (`flicker_rate`, revisions, unstable word edits)
  - Chunk latency percentiles (`p50`, `p95`, `p99`), `flush_ms_mean`, `first_token_ms_mean`
  - Honest `RTF` (includes flush decode time) & Peak RSS (OS-aware)
  - Grid sweep (`chunk_ms` x `num_threads` x `decoding_method`) & concurrency throughput
"""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from edge_asr.audio import (
    StreamingLogMelExtractor,
    generate_synthetic_speech_wav,
    iter_audio_chunks,
    read_wav_pcm16,
)
from edge_asr.decoders import StreamingCTCGreedyDecoder
from edge_asr.metrics import (
    StreamingLatencyTracker,
    compute_cer,
    compute_wer,
    get_peak_rss_mib,
    normalize_vietnamese_text,
)
from edge_asr.plotting import PALETTE, add_badge, apply_publication_style, style_axes
from edge_asr.runtime_sherpa import SherpaStreamingAsrRunner, TranscriptEvent
from edge_asr.streaming_model import (
    StatefulOnnxStreamingEngine,
    StreamingModelConfig,
    build_stateful_streaming_asr_onnx,
)


class BenchmarkManifestItem(BaseModel):
    wav: Path
    ref: str = ""


class BenchmarkConfigResult(BaseModel):
    backend: Literal["track_b", "sherpa"]
    model_key: str
    chunk_ms: int
    num_threads: int
    decoding_method: str
    concurrency: int
    load_ms: float
    num_utterances: int
    total_audio_s: float
    wall_time_s: float
    rtf_mean: float
    rtf_p95: float
    chunk_p50_ms: float
    chunk_p95_ms: float
    chunk_p99_ms: float
    flush_ms_mean: float
    first_token_ms_mean: float | None = None
    corpus_wer: float | None = None
    corpus_cer: float | None = None
    partial_flicker_rate: float
    partial_revisions: int
    total_partials: int
    throughput_x_realtime: float
    peak_rss_mib: float
    sample_transcripts: list[str] = Field(default_factory=list)


class BenchmarkSuiteReport(BaseModel):
    schema_version: str = "1.0.0"
    backend: Literal["track_b", "sherpa"]
    model_key: str
    results: list[BenchmarkConfigResult]


def compute_partial_stability(events: list[TranscriptEvent]) -> dict[str, float | int]:
    """Measure partial-caption flicker (revisions that retract/rewrite previous words).

    Uses Vietnamese NFC normalized word tokens and resets utterance history on ``is_final``.
    """
    total_partials = 0
    comparisons = 0
    revisions = 0
    unstable_word_edits = 0
    prev_words: list[str] | None = None

    for ev in events:
        if ev.is_final:
            prev_words = None
            continue
        words = normalize_vietnamese_text(ev.text).split()
        total_partials += 1
        if prev_words is not None:
            comparisons += 1
            is_monotonic = len(words) >= len(prev_words) and words[: len(prev_words)] == prev_words
            if not is_monotonic:
                revisions += 1
                lcp = 0
                for a, b in zip(prev_words, words, strict=False):
                    if a == b:
                        lcp += 1
                    else:
                        break
                unstable_word_edits += len(prev_words) - lcp
        prev_words = words

    flicker_rate = revisions / float(comparisons) if comparisons > 0 else 0.0
    return {
        "total_partials": total_partials,
        "comparisons": comparisons,
        "revisions": revisions,
        "unstable_word_edits": unstable_word_edits,
        "flicker_rate": round(flicker_rate, 4),
    }


def load_manifest_jsonl(manifest_path: Path) -> list[BenchmarkManifestItem]:
    """Load JSONL manifest rows: ``{\"wav\": \"path/to.wav\", \"ref\": \"ground truth\"}``."""
    items: list[BenchmarkManifestItem] = []
    base = manifest_path.parent
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        text = raw.strip()
        if not text:
            continue
        obj = json.loads(text)
        if "wav" not in obj:
            raise ValueError(f"Manifest line {line_no} missing required 'wav' field")
        wav_path = Path(str(obj["wav"]))
        if not wav_path.is_absolute():
            wav_path = (base / wav_path).resolve()
        items.append(BenchmarkManifestItem(wav=wav_path, ref=str(obj.get("ref", ""))))
    if not items:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return items


def _run_track_b_utterance(
    onnx_path: Path,
    cfg: StreamingModelConfig,
    samples: np.ndarray,
    sample_rate: int,
    chunk_ms: int,
    num_threads: int,
) -> tuple[list[TranscriptEvent], dict[str, float], list[float]]:
    extractor = StreamingLogMelExtractor(sample_rate=sample_rate, n_mels=cfg.feat_dim)
    engine = StatefulOnnxStreamingEngine(onnx_path, cfg=cfg, intra_op_num_threads=num_threads)
    decoder = StreamingCTCGreedyDecoder()
    tracker = StreamingLatencyTracker()
    chunk_samples = max(160, int(sample_rate * chunk_ms / 1000))
    events: list[TranscriptEvent] = []
    all_chunks_ms: list[float] = []
    cursor_s = 0.0
    last_text = ""

    for chunk in iter_audio_chunks(samples, chunk_samples, sample_rate=sample_rate):
        t0 = time.perf_counter()
        feats = extractor.accept_waveform(chunk)
        if feats.shape[0] > 0:
            logits, _ = engine.step(feats)
            decoder.decode_chunk(logits)
        infer_ms = (time.perf_counter() - t0) * 1e3
        audio_s = chunk.size / float(sample_rate)
        cursor_s += audio_s
        tracker.record_chunk(audio_s, infer_ms)
        all_chunks_ms.append(infer_ms)
        txt = decoder.text().strip()
        if txt and not last_text:
            tracker.mark_first_token(cursor_s * 1000.0 + infer_ms)
        if txt and txt != last_text:
            events.append(
                TranscriptEvent(
                    text=txt,
                    is_final=False,
                    timestamp_s=round(cursor_s, 3),
                    infer_ms=round(infer_ms, 2),
                )
            )
            last_text = txt

    # Flush tail silence matching streaming end-of-utterance protocol.
    t_f0 = time.perf_counter()
    tail_feats = extractor.accept_waveform(np.zeros(400, dtype=np.float32))
    if tail_feats.shape[0] > 0:
        logits, _ = engine.step(tail_feats)
        decoder.decode_chunk(logits)
    flush_ms = (time.perf_counter() - t_f0) * 1e3
    tracker.record_flush(flush_ms)
    final_txt = decoder.text().strip()
    if final_txt:
        tracker.mark_endpoint(flush_ms)
        events.append(
            TranscriptEvent(
                text=final_txt,
                is_final=True,
                timestamp_s=round(cursor_s, 3),
                infer_ms=round(flush_ms, 2),
            )
        )
    summary = tracker.summarize()
    return events, summary.model_dump(), all_chunks_ms


def _render_report_md(report: BenchmarkSuiteReport) -> str:
    rows = []
    for r in report.results:
        wer_str = f"{r.corpus_wer * 100:.2f}%" if r.corpus_wer is not None else "-"
        cer_str = f"{r.corpus_cer * 100:.2f}%" if r.corpus_cer is not None else "-"
        ft_str = f"{r.first_token_ms_mean:.1f} ms" if r.first_token_ms_mean is not None else "-"
        rows.append(
            f"| `{r.chunk_ms} ms` | `{r.num_threads}` | `{r.decoding_method}` | `{r.concurrency}` "
            f"| `{r.rtf_mean:.5f}` | `{r.chunk_p95_ms:.3f} ms` | `{r.flush_ms_mean:.2f} ms` "
            f"| `{ft_str}` | `{r.throughput_x_realtime:.1f}×` | `{r.partial_flicker_rate:.3f}` "
            f"| {wer_str} | {cer_str} | `{r.peak_rss_mib:.1f} MiB` |"
        )
    table = "\n".join(rows)
    return (
        f"# Streaming ASR Benchmark Report - `{report.model_key}` ({report.backend})\n\n"
        "| Chunk | Threads | Decoding | Conc | RTF mean | Chunk p95 | Flush mean "
        "| First-Token | Throughput | Flicker | WER | CER | Peak RSS |\n"
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: "
        "| ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"{table}\n"
    )


def plot_benchmark_suite(report: BenchmarkSuiteReport, plot_path: Path) -> Path:
    """Save a publication-grade 2-panel Pareto & Concurrency chart."""
    apply_publication_style()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.3, 4.35))

    single = [r for r in report.results if r.concurrency == 1]
    if single:
        threads_vals = sorted({r.num_threads for r in single})
        colors = [PALETTE["emerald"], PALETTE["blue"], PALETTE["amber"], PALETTE["violet"]]
        for idx, th in enumerate(threads_vals):
            sub = sorted([r for r in single if r.num_threads == th], key=lambda x: x.chunk_ms)
            xs = [r.chunk_ms for r in sub]
            ys = [r.rtf_mean for r in sub]
            col = colors[idx % len(colors)]
            ax1.plot(
                xs,
                ys,
                marker="o",
                ms=6.0,
                lw=1.9,
                color=col,
                label=f"{th} thread(s)",
            )
            y_offset = -14 if idx == 0 else 9
            va_align = "top" if idx == 0 else "bottom"
            for r in sub:
                ax1.annotate(
                    f"p95={r.chunk_p95_ms:.2f}ms",
                    (r.chunk_ms, r.rtf_mean),
                    textcoords="offset points",
                    xytext=(0, y_offset),
                    ha="center",
                    va=va_align,
                    fontsize=6.9,
                    color=col,
                    fontweight="bold",
                )
    style_axes(
        ax1,
        title="Đánh đổi Chunk Size vs RTF (Sweep)",
        subtitle="Thấp hơn là nhanh hơn · Mỗi điểm kèm độ trễ chunk p95",
        xlabel="Chunk size (ms)",
        ylabel="Mean RTF (gồm cả flush)",
        grid_axis="both",
    )
    if single:
        ys_all = [r.rtf_mean for r in single]
        ax1.set_ylim(min(ys_all) * 0.62, max(ys_all) * 1.15)
        ax1.set_xticks(sorted({r.chunk_ms for r in single}))
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=7.6)

    # Right panel: Concurrency scaling (throughput x realtime vs p95 latency)
    base_chunk = report.results[0].chunk_ms
    base_th = report.results[0].num_threads
    conc_rows = sorted(
        [r for r in report.results if r.chunk_ms == base_chunk and r.num_threads == base_th],
        key=lambda x: x.concurrency,
    )
    if not conc_rows:
        conc_rows = sorted(report.results, key=lambda x: x.concurrency)
    x_pos = np.arange(len(conc_rows))
    tp = [r.throughput_x_realtime for r in conc_rows]
    p95s = [r.chunk_p95_ms for r in conc_rows]
    bars = ax2.bar(
        x_pos,
        tp,
        width=0.46,
        color=PALETTE["sky"],
        edgecolor="#FFFFFF",
        lw=0.8,
        label="Throughput (× realtime)",
    )
    for bar, p95_val in zip(bars, p95s, strict=True):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(tp) * 0.03,
            f"{h:.0f}×\n(p95={p95_val:.2f}ms)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    style_axes(
        ax2,
        title="Thông lượng theo số luồng đồng thời",
        subtitle=f"chunk={base_chunk} ms · {base_th} thread/engine · Tổng audio / wall-time",
        xlabel="Số stream chạy song song (concurrency)",
        ylabel="Throughput (× realtime)",
        grid_axis="y",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{r.concurrency} stream(s)" for r in conc_rows], fontsize=8.3)
    ax2.set_ylim(0, max(tp) * 1.42 if tp else 10)
    add_badge(ax2, f"Model: {report.model_key}", x=0.98, y=0.95, color=PALETTE["slate"])

    fig.tight_layout(w_pad=2.3)
    fig.subplots_adjust(bottom=0.23)
    fig.savefig(plot_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return plot_path


def run_benchmark_suite(
    *,
    backend: Literal["track_b", "sherpa"] = "track_b",
    model_key: str = "track_b_stateful_onnx",
    models_dir: Path | None = None,
    manifest_path: Path | None = None,
    chunk_ms_list: list[int] | None = None,
    threads_list: list[int] | None = None,
    decoding_methods: list[str] | None = None,
    concurrency_list: list[int] | None = None,
    runs: int = 1,
    output_dir: Path | None = None,
    plot_path: Path | None = None,
) -> BenchmarkSuiteReport:
    """Execute a sweep/concurrency Streaming ASR benchmark suite and persist reports."""
    chunks = chunk_ms_list or [80, 160]
    threads = threads_list or [1]
    decodings = decoding_methods or ["greedy_search"]
    concurrencies = concurrency_list or [1]
    runs = max(1, int(runs))

    if manifest_path is not None:
        manifest_items = load_manifest_jsonl(manifest_path)
        dataset: list[tuple[np.ndarray, int, str]] = []
        for item in manifest_items:
            samples, sr = read_wav_pcm16(item.wav)
            if sr != 16000:
                raise ValueError(f"Expected 16 kHz WAV for benchmark, got {sr} Hz: {item.wav}")
            dataset.append((samples, sr, item.ref))
    else:
        dataset = [
            (generate_synthetic_speech_wav(duration_sec=2.8, seed=42 + i), 16000, "")
            for i in range(2)
        ]

    has_refs = any(ref.strip() for _, _, ref in dataset)
    results: list[BenchmarkConfigResult] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_onnx = Path(tmp) / "track_b_bench.onnx"
        cfg = StreamingModelConfig()
        if backend == "track_b":
            build_stateful_streaming_asr_onnx(tmp_onnx, cfg=cfg, seed=42)

        for dec in decodings:
            for th in threads:
                load_t0 = time.perf_counter()
                sherpa_runner: SherpaStreamingAsrRunner | None = None
                if backend == "sherpa":
                    if models_dir is None:
                        raise ValueError("models_dir is required for backend='sherpa'")
                    sherpa_runner = SherpaStreamingAsrRunner(
                        model_key=model_key,
                        models_dir=models_dir,
                        num_threads=th,
                        decoding_method=dec,
                    )
                else:
                    # Measure cold session load for Track B once per thread config.
                    StatefulOnnxStreamingEngine(tmp_onnx, cfg=cfg, intra_op_num_threads=th)
                load_ms = (time.perf_counter() - load_t0) * 1e3

                # Excluded warm-up pass on utterance #0 to stabilize allocator/thread pools.
                w_wav, w_sr, _ = dataset[0]
                if backend == "track_b":
                    _run_track_b_utterance(tmp_onnx, cfg, w_wav, w_sr, chunks[0], th)
                else:
                    assert sherpa_runner is not None
                    sherpa_runner.stream_samples(
                        iter_audio_chunks(w_wav, int(w_sr * chunks[0] / 1000), sample_rate=w_sr),
                        w_sr,
                    )

                for ch_ms in chunks:
                    for conc in concurrencies:
                        jobs = dataset * runs

                        def _exec_one(
                            row: tuple[np.ndarray, int, str],
                            _ch: int = ch_ms,
                            _th: int = th,
                            _runner: SherpaStreamingAsrRunner | None = sherpa_runner,
                        ) -> tuple[list[TranscriptEvent], dict[str, float], str, str]:
                            wav_arr, sr_val, ref_txt = row
                            if backend == "track_b":
                                evs, summ, _ = _run_track_b_utterance(
                                    tmp_onnx, cfg, wav_arr, sr_val, _ch, _th
                                )
                            else:
                                assert _runner is not None
                                c_samples = max(160, int(sr_val * _ch / 1000))
                                evs, s_obj = _runner.stream_samples(
                                    iter_audio_chunks(wav_arr, c_samples, sample_rate=sr_val),
                                    sr_val,
                                )
                                summ = s_obj.model_dump()
                            final_txt = " ".join(e.text for e in evs if e.is_final).strip()
                            return evs, summ, final_txt, ref_txt

                        t_wall0 = time.perf_counter()
                        if conc <= 1:
                            outputs = [_exec_one(j) for j in jobs]
                        else:
                            with ThreadPoolExecutor(max_workers=conc) as pool:
                                outputs = list(pool.map(_exec_one, jobs))
                        wall_s = max(time.perf_counter() - t_wall0, 1e-6)

                        rtfs = [float(o[1]["rtf"]) for o in outputs]
                        p50s = [float(o[1]["chunk_p50_ms"]) for o in outputs]
                        p95s = [float(o[1]["chunk_p95_ms"]) for o in outputs]
                        p99s = [float(o[1]["chunk_p99_ms"]) for o in outputs]
                        flushes = [float(o[1].get("flush_infer_ms", 0.0)) for o in outputs]
                        fts = [
                            float(o[1]["first_token_latency_ms"])
                            for o in outputs
                            if o[1].get("first_token_latency_ms") is not None
                        ]
                        total_audio_s = sum(float(o[1]["audio_duration_s"]) for o in outputs)

                        tot_partials = 0
                        tot_revs = 0
                        tot_comps = 0
                        wer_errs = 0
                        wer_ref_len = 0
                        cer_errs = 0
                        cer_ref_len = 0
                        samples_txt: list[str] = []

                        for evs, _, hyp, ref in outputs:
                            st = compute_partial_stability(evs)
                            tot_partials += int(st["total_partials"])
                            tot_revs += int(st["revisions"])
                            tot_comps += int(st["comparisons"])
                            if len(samples_txt) < 3 and hyp:
                                samples_txt.append(hyp)
                            if has_refs and ref.strip():
                                wr = compute_wer(ref, hyp)
                                cr = compute_cer(ref, hyp)
                                wer_errs += (
                                    int(wr["substitutions"])
                                    + int(wr["deletions"])
                                    + int(wr["insertions"])
                                )
                                wer_ref_len += int(wr["ref_len"])
                                cer_errs += (
                                    int(cr["substitutions"])
                                    + int(cr["deletions"])
                                    + int(cr["insertions"])
                                )
                                cer_ref_len += int(cr["ref_len"])

                        results.append(
                            BenchmarkConfigResult(
                                backend=backend,
                                model_key=model_key,
                                chunk_ms=ch_ms,
                                num_threads=th,
                                decoding_method=dec,
                                concurrency=conc,
                                load_ms=round(load_ms, 2),
                                num_utterances=len(outputs),
                                total_audio_s=round(total_audio_s, 3),
                                wall_time_s=round(wall_s, 4),
                                rtf_mean=round(float(np.mean(rtfs)), 5),
                                rtf_p95=round(float(np.percentile(rtfs, 95)), 5),
                                chunk_p50_ms=round(float(np.mean(p50s)), 3),
                                chunk_p95_ms=round(float(np.percentile(p95s, 95)), 3),
                                chunk_p99_ms=round(float(np.percentile(p99s, 99)), 3),
                                flush_ms_mean=round(float(np.mean(flushes)), 2),
                                first_token_ms_mean=(
                                    round(float(np.mean(fts)), 2) if fts else None
                                ),
                                corpus_wer=(
                                    round(wer_errs / float(wer_ref_len), 5)
                                    if wer_ref_len > 0
                                    else None
                                ),
                                corpus_cer=(
                                    round(cer_errs / float(cer_ref_len), 5)
                                    if cer_ref_len > 0
                                    else None
                                ),
                                partial_flicker_rate=round(
                                    tot_revs / float(tot_comps) if tot_comps > 0 else 0.0, 4
                                ),
                                partial_revisions=tot_revs,
                                total_partials=tot_partials,
                                throughput_x_realtime=round(total_audio_s / wall_s, 2),
                                peak_rss_mib=get_peak_rss_mib(),
                                sample_transcripts=samples_txt,
                            )
                        )

    report = BenchmarkSuiteReport(backend=backend, model_key=model_key, results=results)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "benchmark_results.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "benchmark_report.md").write_text(_render_report_md(report), encoding="utf-8")
    if plot_path is not None:
        plot_benchmark_suite(report, plot_path)
    return report
