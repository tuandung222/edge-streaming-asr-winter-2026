"""Unit and end-to-end tests for edge_asr (Tracks A, B, and C)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edge_asr.audio import (
    PCM16RingBuffer,
    StreamingLogMelExtractor,
    generate_synthetic_speech_wav,
    read_wav_pcm16,
    write_wav_pcm16,
)
from edge_asr.decoders import (
    StreamingCTCGreedyDecoder,
    StreamingCTCPrefixBeamDecoder,
    StreamingRNNTGreedyDecoder,
)
from edge_asr.metrics import compute_cer, compute_wer, get_peak_rss_mib
from edge_asr.paths import get_android_dir, get_native_dir
from edge_asr.quantization import (
    collect_streaming_calibration_inputs,
    evaluate_streaming_quant_parity,
    quantize_streaming_dynamic_uint8,
    quantize_streaming_static_qdq,
)
from edge_asr.release_gate import (
    ReleaseGateThresholds,
    evaluate_streaming_gate,
    run_release_gate,
    validate_native_and_android_project,
)
from edge_asr.runtime_sherpa import MODEL_REGISTRY, _safe_extract_tar_bz2, sha256_file
from edge_asr.streaming_model import (
    StatefulOnnxStreamingEngine,
    StreamingModelConfig,
    algorithmic_latency_ms,
    build_stateful_streaming_asr_onnx,
    numpy_streaming_step,
)
from edge_asr.vad_endpoint import EndpointConfig, EnergyVad, StreamingEndpointDetector


def test_ring_buffer_wrap_and_overflow() -> None:
    rb = PCM16RingBuffer(capacity_samples=8)
    assert rb.push(np.arange(5, dtype=np.float32)) == 5
    np.testing.assert_allclose(rb.pop(3), np.array([0, 1, 2], dtype=np.float32))
    assert rb.push(np.arange(5, 11, dtype=np.float32)) == 6
    assert rb.available == 8 and rb.dropped_samples == 0
    # Overflow drops oldest sample (3)
    rb.push(np.array([99.0], dtype=np.float32))
    assert rb.dropped_samples == 1
    np.testing.assert_allclose(rb.peek(2), np.array([4, 5], dtype=np.float32))
    np.testing.assert_allclose(rb.pop(8), np.array([4, 5, 6, 7, 8, 9, 10, 99], dtype=np.float32))


def test_streaming_log_mel_matches_offline_exact(tmp_path: Path) -> None:
    wav = generate_synthetic_speech_wav(duration_sec=2.0, seed=7)
    wav_path = write_wav_pcm16(tmp_path / "test.wav", wav, 16000)
    loaded, sr = read_wav_pcm16(wav_path)
    assert sr == 16000

    ext = StreamingLogMelExtractor()
    offline = ext.extract_offline(loaded)
    ext.reset()
    parts = [ext.accept_waveform(loaded[i : i + 1234]) for i in range(0, loaded.size, 1234)]
    streamed = np.concatenate([p for p in parts if p.size > 0], axis=0)
    assert streamed.shape[0] <= offline.shape[0]
    max_diff = float(np.max(np.abs(offline[: streamed.shape[0]] - streamed)))
    assert max_diff < 1e-5


def test_energy_vad_and_endpoint_rules() -> None:
    wav = generate_synthetic_speech_wav(duration_sec=3.2, seed=42)
    vad = EnergyVad(threshold_db=-35.0, min_speech_ms=160, min_silence_ms=320)
    segs = vad.accept_waveform(wav) + vad.flush()
    assert len(segs) >= 2

    ep = StreamingEndpointDetector(EndpointConfig(1.0, 0.5, 2.0))
    assert ep.update(False, True, 0.6) == (False, None)
    assert ep.update(False, True, 0.5) == (True, "rule1_long_silence")
    ep.reset()
    assert ep.update(True, True, 0.6) == (True, "rule2_trailing_silence_after_speech")
    ep.reset()
    assert ep.update(True, False, 2.1) == (True, "rule3_max_utterance")


@pytest.mark.parametrize("chunk_t", [1, 4, 8])
def test_stateful_onnx_matches_numpy_reference(tmp_path: Path, chunk_t: int) -> None:
    cfg = StreamingModelConfig()
    fp32 = tmp_path / "asr.onnx"
    _, weights = build_stateful_streaming_asr_onnx(fp32, cfg=cfg, seed=11)
    assert algorithmic_latency_ms(chunk_t) == pytest.approx(chunk_t * 10.0)

    eng = StatefulOnnxStreamingEngine(fp32, cfg=cfg)
    cc = np.zeros((1, cfg.hidden_dim, cfg.conv_cache_len), dtype=np.float32)
    kc = np.zeros((1, cfg.cache_len, cfg.hidden_dim), dtype=np.float32)
    vc = np.zeros((1, cfg.cache_len, cfg.hidden_dim), dtype=np.float32)

    rng = np.random.default_rng(99)
    for _ in range(5):
        xc = rng.normal(0.0, 1.0, size=(1, chunk_t, cfg.feat_dim)).astype(np.float32)
        y_ref, cc, kc, vc = numpy_streaming_step(xc, cc, kc, vc, weights, cfg)
        y_ox, lat_ms = eng.step(xc)
        assert lat_ms > 0.0
        np.testing.assert_allclose(y_ox, y_ref, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(eng.conv_cache, cc, atol=1e-5)
        np.testing.assert_allclose(eng.k_cache, kc, atol=1e-5)
        np.testing.assert_allclose(eng.v_cache, vc, atol=1e-5)


def test_streaming_quantization_dyn_and_qdq_parity(tmp_path: Path) -> None:
    cfg = StreamingModelConfig()
    fp32 = tmp_path / "fp32.onnx"
    dyn = tmp_path / "dyn.onnx"
    qdq = tmp_path / "qdq.onnx"
    build_stateful_streaming_asr_onnx(fp32, cfg=cfg, seed=42)

    ext = StreamingLogMelExtractor()
    calib_seqs = [
        ext.extract_offline(generate_synthetic_speech_wav(2.0, seed=1 + i)) for i in range(2)
    ]
    eval_seqs = [
        ext.extract_offline(generate_synthetic_speech_wav(2.0, seed=50 + i)) for i in range(3)
    ]
    calib_inputs = collect_streaming_calibration_inputs(fp32, calib_seqs, 4, cfg)
    quantize_streaming_dynamic_uint8(fp32, dyn)
    quantize_streaming_static_qdq(fp32, qdq, calib_inputs)

    for qpath in (dyn, qdq):
        res = evaluate_streaming_quant_parity(fp32, qpath, eval_seqs, 4, cfg)
        assert float(res["mean_cosine_sim"]) >= 0.985
        assert float(res["top1_agreement"]) >= 0.95
        assert float(res["mean_kl_div"]) <= 0.05


def test_streaming_decoders_cross_chunk() -> None:
    seq = [1, 1, 0, 1, 2, 2, 0, 2]
    logits = np.full((len(seq), 32), -5.0, dtype=np.float32)
    for t, tok in enumerate(seq):
        logits[t, tok] = 6.0

    greedy = StreamingCTCGreedyDecoder()
    beam = StreamingCTCPrefixBeamDecoder(beam_size=4)
    for i in range(0, len(seq), 2):
        greedy.decode_chunk(logits[i : i + 2])
        beam_ids, _ = beam.decode_chunk(logits[i : i + 2])
    assert greedy.token_ids() == [1, 1, 2, 2]
    assert beam_ids == [1, 1, 2, 2]

    rnnt = StreamingRNNTGreedyDecoder(max_symbols_per_frame=3)
    emits = [0]

    def _joiner(_enc: np.ndarray, _prev: int) -> np.ndarray:
        out = np.full(32, -5.0, dtype=np.float32)
        if emits[0] < 2:
            out[2] = 6.0
            emits[0] += 1
        else:
            out[0] = 6.0
            emits[0] = 0
        return out

    assert rnnt.decode_chunk(np.zeros((2, 8), dtype=np.float32), _joiner) == [2, 2, 2, 2]


def test_vietnamese_nfc_wer_cer_and_rss() -> None:
    import unicodedata

    ref = "Hóa đơn tháng mười hai."
    hyp_nfd = unicodedata.normalize("NFD", "hóa đơn tháng mười hai")
    assert compute_wer(ref, hyp_nfd)["wer"] == 0.0
    assert compute_cer(ref, hyp_nfd)["cer"] == 0.0
    assert compute_wer("hóa đơn", "hòa đơn")["wer"] == 0.5
    assert get_peak_rss_mib() > 0.0


def test_model_registry_includes_gipformer_and_sha256(tmp_path: Path) -> None:
    assert "gipformer1.5-68m-vi-streaming-int8" in MODEL_REGISTRY
    spec = MODEL_REGISTRY["gipformer1.5-68m-vi-streaming-int8"]
    assert spec.mode == "true_streaming" and spec.archive_type == "hf_files"
    assert len(spec.files) == 4
    assert set(spec.file_sha256) == set(spec.files)
    assert all(len(h) == 64 for h in spec.file_sha256.values())
    assert len(MODEL_REGISTRY["vi-zipformer-30m-int8"].sha256 or "") == 64
    assert len(MODEL_REGISTRY["silero-vad-v5"].sha256 or "") == 64
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert len(sha256_file(f)) == 64

    # Reject path-traversal archive entries cleanly.
    import io
    import tarfile

    bad_tar = tmp_path / "bad.tar.bz2"
    with tarfile.open(bad_tar, "w:bz2") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"nope"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        _safe_extract_tar_bz2(bad_tar, tmp_path / "out")


def test_native_android_audit_and_fail_closed_gate(tmp_path: Path) -> None:
    audit = validate_native_and_android_project(get_native_dir(), get_android_dir())
    assert audit["passed_count"] == audit["total_checks"] == 12
    assert audit["all_passed"] is True

    bad_nan = evaluate_streaming_gate(
        cosine_sim=float("nan"),
        kl_div=0.0,
        top1_agreement=1.0,
        model_size_mb=1.0,
        chunk_p95_ms=1.0,
        rtf=0.01,
        fbank_diff=0.0,
        thresholds=ReleaseGateThresholds(),
    )
    assert bad_nan.passed is False

    manifest = run_release_gate("2026-12-21", tmp_path / "gate", tmp_path / "rep.qmd", force=True)
    assert manifest.gate_passed is True
    assert (tmp_path / "rep.qmd").is_file()

    # Subprocess must exit 1 when gate_passed is False.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import edge_asr.release_gate as rg; from pathlib import Path; "
                f"m = rg.run_release_gate('2026-12-21', Path(r'{tmp_path / 'g2'}'), "
                f"Path(r'{tmp_path / 'r2.qmd'}'), force=True); "
                "m = m.model_copy(update={'gate_passed': False}); "
                "rg.run_release_gate = lambda *a, **kw: m; "
                "rg.main()"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
