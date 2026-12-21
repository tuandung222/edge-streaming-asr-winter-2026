"""Lab 02 (Track A): Production sherpa-onnx streaming ASR (Gipformer 1.5 & Vi-30M+VAD).

Default mode runs offline on synthetic WAV (CI-safe).
Optional live modes download real Vietnamese models into --models-dir:
    uv run --with sherpa-onnx --with sherpa-onnx-core \
      python labs/lab02_production_sherpa_vi_benchmark.py --live-gipformer
"""

from __future__ import annotations

import argparse
from pathlib import Path

from edge_asr.audio import generate_synthetic_speech_wav, iter_audio_chunks
from edge_asr.metrics import compute_cer, compute_wer
from edge_asr.runtime_sherpa import MODEL_REGISTRY, SherpaStreamingAsrRunner, download_model_atomic
from edge_asr.vad_endpoint import EndpointConfig, EnergyVad, StreamingEndpointDetector


def _run_offline_vad_endpoint_demo() -> None:
    wav = generate_synthetic_speech_wav(duration_sec=3.2, seed=42)
    vad = EnergyVad(threshold_db=-35.0, min_speech_ms=160, min_silence_ms=320)
    ep = StreamingEndpointDetector(EndpointConfig(rule2_min_trailing_silence_s=0.6))
    segs = []
    endpoints = []
    for i, chunk in enumerate(iter_audio_chunks(wav, chunk_samples=1600)):  # 100 ms
        segs.extend(vad.accept_waveform(chunk))
        is_sil = not vad.is_speech_frame(chunk)
        hit, rule = ep.update(decoded_non_empty=True, is_silence=is_sil, duration_s=0.1)
        if hit:
            endpoints.append((round((i + 1) * 0.1, 2), rule))
            ep.reset()
    segs.extend(vad.flush())
    print(f"=== Offline EnergyVAD + Endpointing Demo ===\n  segments={len(segs)} | ep={endpoints}")
    assert len(segs) >= 2

    wer = compute_wer("xin chào việt nam.", "Xin chao Việt Nam")
    cer = compute_cer("hóa đơn", "hòa đơn")
    print(f"  Vietnamese NFC check: WER={wer['wer']} | CER={cer['cer']}")
    print("  Registered production models:")
    for key, spec in MODEL_REGISTRY.items():
        if spec.mode in {"true_streaming", "vad_segmented"}:
            print(f"    - {key:<34} | {spec.mode:<14} | ~{spec.approx_mb:>3} MB | {spec.license}")


def _run_live(model_key: str, sample_key: str, models_dir: Path) -> None:
    download_model_atomic(model_key, models_dir)
    if MODEL_REGISTRY[model_key].mode == "vad_segmented":
        download_model_atomic("silero-vad-v5", models_dir)
    wav_path, _ = download_model_atomic(sample_key, models_dir)
    runner = SherpaStreamingAsrRunner(model_key, models_dir, num_threads=2)
    events, summary = runner.stream_wav_file(wav_path, chunk_ms=100)
    print(f"\n=== LIVE: {model_key} on {wav_path.name} ===")
    for ev in events:
        tag = "FINAL" if ev.is_final else "PART "
        print(f"  [{ev.timestamp_s:5.2f}s | {ev.infer_ms:5.1f} ms] {tag}: {ev.text}")
    print(
        f"  SUMMARY: rtf={summary.rtf:.4f} | p95={summary.chunk_p95_ms:.2f} ms "
        f"| rss={summary.peak_rss_mib} MiB"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-gipformer", action="store_true")
    parser.add_argument("--live-vi-30m", action="store_true")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    _run_offline_vad_endpoint_demo()
    if args.live_gipformer:
        _run_live("gipformer1.5-68m-vi-streaming-int8", "gipformer-sample-1", args.models_dir)
    if args.live_vi_30m:
        _run_live("vi-zipformer-30m-int8", "sample-vi-wav", args.models_dir)
    print("\nLab 02 PASSED.")


if __name__ == "__main__":
    main()
