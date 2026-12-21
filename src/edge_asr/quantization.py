"""Track B: Streaming ONNX INT8 quantization (Dynamic UINT8 & Static QDQ) + drift parity."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)

from edge_asr.decoders import StreamingCTCGreedyDecoder
from edge_asr.streaming_model import StatefulOnnxStreamingEngine, StreamingModelConfig


class _ChunkCalibrationReader(CalibrationDataReader):
    """Streams real stateful (x, conv_cache, k_cache, v_cache) dicts for QDQ calibration."""

    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._samples = samples
        self._iter = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._samples)


def collect_streaming_calibration_inputs(
    fp32_path: Path,
    feature_sequences: list[np.ndarray],
    chunk_frames: int = 4,
    cfg: StreamingModelConfig | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run FP32 streaming engine to capture realistic cache distributions for QDQ calibration."""
    cfg = cfg or StreamingModelConfig()
    engine = StatefulOnnxStreamingEngine(fp32_path, cfg=cfg)
    samples: list[dict[str, np.ndarray]] = []
    for seq in feature_sequences:
        engine.reset()
        for start in range(0, seq.shape[0], chunk_frames):
            chunk = seq[start : start + chunk_frames]
            if chunk.shape[0] == 0:
                continue
            feeds = {k: v.copy() for k, v in engine.get_feed_dict(chunk).items()}
            samples.append(feeds)
            engine.step(chunk)
    return samples


def quantize_streaming_dynamic_uint8(fp32_path: Path, out_path: Path) -> Path:
    """Quantize MatMul weights to UINT8 dynamically while keeping state Slice/Concat in FP32."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
    )
    return out_path


def quantize_streaming_static_qdq(
    fp32_path: Path,
    out_path: Path,
    calib_inputs: list[dict[str, np.ndarray]],
) -> Path:
    """Quantize streaming ONNX model to Static INT8 QDQ with safe temp cleanup."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reader = _ChunkCalibrationReader(calib_inputs)
    with tempfile.TemporaryDirectory() as tmp:
        prep_path = Path(tmp) / "prep.onnx"
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            model_in = prep_path if prep_path.is_file() else fp32_path
        except Exception:
            model_in = fp32_path
        quantize_static(
            model_input=str(model_in),
            model_output=str(out_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Conv"],
        )
    return out_path


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def evaluate_streaming_quant_parity(
    fp32_path: Path,
    quant_path: Path,
    feature_sequences: list[np.ndarray],
    chunk_frames: int = 4,
    cfg: StreamingModelConfig | None = None,
) -> dict[str, float | int]:
    """Compare FP32 vs quantized stateful ONNX chunk-by-chunk with carried cache drift."""
    cfg = cfg or StreamingModelConfig()
    fp32_eng = StatefulOnnxStreamingEngine(fp32_path, cfg=cfg)
    quant_eng = StatefulOnnxStreamingEngine(quant_path, cfg=cfg)

    cos_sims: list[float] = []
    kl_divs: list[float] = []
    top1_hits = 0
    total_frames = 0
    ctc_exact_matches = 0
    max_cache_drift = 0.0
    fp32_lat_ms: list[float] = []
    quant_lat_ms: list[float] = []

    for seq in feature_sequences:
        fp32_eng.reset()
        quant_eng.reset()
        dec_fp32 = StreamingCTCGreedyDecoder()
        dec_quant = StreamingCTCGreedyDecoder()
        for start in range(0, seq.shape[0], chunk_frames):
            chunk = seq[start : start + chunk_frames]
            if chunk.shape[0] == 0:
                continue
            y_ref, ms_ref = fp32_eng.step(chunk)
            y_q, ms_q = quant_eng.step(chunk)
            fp32_lat_ms.append(ms_ref)
            quant_lat_ms.append(ms_q)

            cache_diff = max(
                float(np.max(np.abs(fp32_eng.conv_cache - quant_eng.conv_cache))),
                float(np.max(np.abs(fp32_eng.k_cache - quant_eng.k_cache))),
                float(np.max(np.abs(fp32_eng.v_cache - quant_eng.v_cache))),
            )
            max_cache_drift = max(max_cache_drift, cache_diff)

            dec_fp32.decode_chunk(y_ref)
            dec_quant.decode_chunk(y_q)

            r2, q2 = y_ref[0], y_q[0]
            for t in range(r2.shape[0]):
                a, b = r2[t], q2[t]
                denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
                cos_sims.append(float(np.dot(a, b) / denom))
                pa = np.clip(_softmax(a), 1e-9, 1.0)
                pb = np.clip(_softmax(b), 1e-9, 1.0)
                kl_divs.append(float(np.sum(pa * (np.log(pa) - np.log(pb)))))
                if int(np.argmax(a)) == int(np.argmax(b)):
                    top1_hits += 1
                total_frames += 1

        if dec_fp32.token_ids() == dec_quant.token_ids():
            ctc_exact_matches += 1

    fp32_kb = fp32_path.stat().st_size / 1024.0
    quant_kb = quant_path.stat().st_size / 1024.0
    return {
        "fp32_kb": round(fp32_kb, 2),
        "quant_kb": round(quant_kb, 2),
        "compression_ratio": round(fp32_kb / max(quant_kb, 1e-9), 2),
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 5),
        "mean_kl_div": round(float(np.mean(kl_divs)), 5),
        "top1_agreement": round(top1_hits / max(total_frames, 1), 4),
        "ctc_seq_agreement": round(ctc_exact_matches / max(len(feature_sequences), 1), 4),
        "max_cache_drift": round(max_cache_drift, 5),
        "total_frames": total_frames,
        "num_chunks": len(fp32_lat_ms),
        "fp32_p95_chunk_ms": round(float(np.percentile(fp32_lat_ms, 95)), 4),
        "quant_p95_chunk_ms": round(float(np.percentile(quant_lat_ms, 95)), 4),
    }
