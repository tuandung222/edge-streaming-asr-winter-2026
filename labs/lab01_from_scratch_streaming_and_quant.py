"""Lab 01 (Track B): Streaming Fbank, stateful ONNX, INT8 quantization & CTC/RNN-T decoders."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from edge_asr.audio import StreamingLogMelExtractor, generate_synthetic_speech_wav
from edge_asr.decoders import (
    StreamingCTCGreedyDecoder,
    StreamingCTCPrefixBeamDecoder,
    StreamingRNNTGreedyDecoder,
)
from edge_asr.quantization import (
    collect_streaming_calibration_inputs,
    evaluate_streaming_quant_parity,
    quantize_streaming_dynamic_uint8,
    quantize_streaming_static_qdq,
)
from edge_asr.streaming_model import (
    StatefulOnnxStreamingEngine,
    StreamingModelConfig,
    algorithmic_latency_ms,
    build_stateful_streaming_asr_onnx,
    numpy_streaming_step,
)


def main() -> None:
    ext = StreamingLogMelExtractor()
    wav = generate_synthetic_speech_wav(duration_sec=3.2, seed=42)
    full = ext.extract_offline(wav)
    ext.reset()
    parts = [ext.accept_waveform(wav[i : i + 2560]) for i in range(0, wav.size, 2560)]
    streamed = np.concatenate([p for p in parts if p.size > 0], axis=0)
    fbank_diff = float(np.max(np.abs(full[: streamed.shape[0]] - streamed)))
    print(f"=== 1. Streaming vs Offline Log-Mel Fbank ===\n  max_abs_diff={fbank_diff:.2e}")
    assert fbank_diff < 1e-5

    cfg = StreamingModelConfig()
    print(f"  chunk_frames=4 -> algorithmic lookahead={algorithmic_latency_ms(4):.1f} ms")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        fp32 = td / "asr_fp32.onnx"
        dyn = td / "asr_dyn.onnx"
        qdq = td / "asr_qdq.onnx"
        _, weights = build_stateful_streaming_asr_onnx(fp32, cfg=cfg, seed=42)

        # Verify exact chunk-by-chunk parity against NumPy reference.
        eng = StatefulOnnxStreamingEngine(fp32, cfg=cfg)
        cc = np.zeros((1, cfg.hidden_dim, cfg.conv_cache_len), dtype=np.float32)
        kc = np.zeros((1, cfg.cache_len, cfg.hidden_dim), dtype=np.float32)
        vc = np.zeros((1, cfg.cache_len, cfg.hidden_dim), dtype=np.float32)
        max_onnx_diff = 0.0
        for t0 in range(0, 20, 4):
            xc = full[None, t0 : t0 + 4, :]
            y_ref, cc, kc, vc = numpy_streaming_step(xc, cc, kc, vc, weights, cfg)
            y_ox, _ = eng.step(xc)
            max_onnx_diff = max(max_onnx_diff, float(np.max(np.abs(y_ref - y_ox))))
        print(f"=== 2. Stateful ONNX vs NumPy Parity ===\n  max_abs_diff={max_onnx_diff:.2e}")
        assert max_onnx_diff < 1e-4

        calib_seqs = [
            ext.extract_offline(generate_synthetic_speech_wav(2.4, seed=10 + i)) for i in range(3)
        ]
        eval_seqs = [
            ext.extract_offline(generate_synthetic_speech_wav(2.4, seed=100 + i)) for i in range(4)
        ]
        calib_inputs = collect_streaming_calibration_inputs(fp32, calib_seqs, 4, cfg)
        quantize_streaming_dynamic_uint8(fp32, dyn)
        quantize_streaming_static_qdq(fp32, qdq, calib_inputs)

        print("=== 3. INT8 Streaming Quantization Parity ===")
        for label, path in [("Dynamic UINT8", dyn), ("Static INT8 QDQ", qdq)]:
            r = evaluate_streaming_quant_parity(fp32, path, eval_seqs, 4, cfg)
            print(
                f"  {label:<16} | {r['quant_kb']:>6.2f} KB ({r['compression_ratio']:.2f}x) "
                f"| cos={r['mean_cosine_sim']:.5f} | KL={r['mean_kl_div']:.5f} "
                f"| top1={r['top1_agreement'] * 100:.2f}% | cache_drift={r['max_cache_drift']:.4f}"
            )

    # Cross-chunk CTC & RNN-T decoders check.
    seq = [1, 1, 0, 1, 2, 2, 0, 2]
    logits = np.full((len(seq), 32), -4.0, dtype=np.float32)
    for t, tok in enumerate(seq):
        logits[t, tok] = 6.0
    greedy = StreamingCTCGreedyDecoder()
    beam = StreamingCTCPrefixBeamDecoder(beam_size=4)
    for s in range(0, len(seq), 2):
        greedy.decode_chunk(logits[s : s + 2])
        beam_ids, _ = beam.decode_chunk(logits[s : s + 2])
    assert greedy.token_ids() == [1, 1, 2, 2]
    assert beam_ids == [1, 1, 2, 2]

    rnnt = StreamingRNNTGreedyDecoder(max_symbols_per_frame=3)
    emits = [0]

    def _joiner(_enc: np.ndarray, _prev: int) -> np.ndarray:
        out = np.full(32, -4.0, dtype=np.float32)
        if emits[0] < 2:
            out[2] = 6.0
            emits[0] += 1
        else:
            out[0] = 6.0
            emits[0] = 0
        return out

    rnnt_ids = rnnt.decode_chunk(np.zeros((2, 8), dtype=np.float32), _joiner)
    assert rnnt_ids == [2, 2, 2, 2]
    print("=== 4. Streaming Decoders ===\n  CTC Greedy/Beam & RNN-T Greedy OK")
    print("\nLab 01 PASSED.")


if __name__ == "__main__":
    main()
