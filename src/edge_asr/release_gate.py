"""Track C: Fail-closed Streaming ASR Release Gate, 12-check native/Android audit & QMD report."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from edge_asr.audio import StreamingLogMelExtractor, generate_synthetic_speech_wav
from edge_asr.metrics import StreamingBenchmarkSummary, StreamingLatencyTracker
from edge_asr.paths import get_android_dir, get_native_dir
from edge_asr.quantization import (
    collect_streaming_calibration_inputs,
    evaluate_streaming_quant_parity,
    quantize_streaming_dynamic_uint8,
    quantize_streaming_static_qdq,
)
from edge_asr.runtime_sherpa import sha256_file
from edge_asr.streaming_model import (
    StatefulOnnxStreamingEngine,
    StreamingModelConfig,
    build_stateful_streaming_asr_onnx,
)

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NDK_VER_RE = re.compile(r'ndkVersion\s*=\s*"(?:2[7-9]|[3-9]\d)\.')


def _strip_comments(text: str) -> str:
    no_block = _BLOCK_COMMENT_RE.sub("", text)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.strip().startswith("//"))


def _atomic_write_text(target: Path, text: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


class ReleaseGateThresholds(BaseModel):
    max_rtf: float = 0.25
    max_chunk_p95_ms: float = 25.0
    min_cosine_sim: float = 0.985
    max_kl_div: float = 0.05
    min_top1_agreement: float = 0.95
    max_model_size_mb: float = 50.0
    max_fbank_stream_diff: float = 1e-4


class GateResult(BaseModel):
    passed: bool
    checks: dict[str, bool]


class ReleaseManifest(BaseModel):
    schema_version: str = "1.0.0"
    run_date: str
    page_size_bytes: int = 16384
    android_audit_passed: bool
    gate_passed: bool
    fbank_stream_max_diff: float
    streaming_bench: StreamingBenchmarkSummary
    artifacts: list[dict[str, object]]


def evaluate_streaming_gate(
    *,
    cosine_sim: float,
    kl_div: float,
    top1_agreement: float,
    model_size_mb: float,
    chunk_p95_ms: float,
    rtf: float,
    fbank_diff: float,
    thresholds: ReleaseGateThresholds | None = None,
) -> GateResult:
    """Fail-closed evaluation rejecting NaN, infinity, negative values, or missed targets."""
    th = thresholds or ReleaseGateThresholds()
    vals = (cosine_sim, kl_div, top1_agreement, model_size_mb, chunk_p95_ms, rtf, fbank_diff)
    all_finite = all(math.isfinite(float(v)) for v in vals)
    checks = {
        "all_finite": all_finite,
        "cosine_sim": all_finite and cosine_sim >= th.min_cosine_sim,
        "kl_div": all_finite and 0.0 <= kl_div <= th.max_kl_div,
        "top1_agreement": all_finite and top1_agreement >= th.min_top1_agreement,
        "model_size_mb": all_finite and 0.0 < model_size_mb <= th.max_model_size_mb,
        "chunk_p95_ms": all_finite and 0.0 < chunk_p95_ms <= th.max_chunk_p95_ms,
        "rtf": all_finite and 0.0 < rtf <= th.max_rtf,
        "fbank_stream_parity": all_finite and 0.0 <= fbank_diff <= th.max_fbank_stream_diff,
    }
    return GateResult(passed=all(checks.values()), checks=checks)


def validate_native_and_android_project(
    native_dir: Path,
    android_dir: Path,
) -> dict[str, object]:
    """Audit C++20 native core & Android app for 16 KB page-size and production safety."""

    def _read(p: Path) -> str:
        return p.read_text(encoding="utf-8") if p.is_file() else ""

    ring_hpp = _strip_comments(_read(native_dir / "include" / "edge_asr" / "ring_buffer.hpp"))
    ctc_hpp = _strip_comments(_read(native_dir / "include" / "edge_asr" / "ctc_decoder.hpp"))
    native_cmake = _read(native_dir / "CMakeLists.txt")
    app_gradle = _strip_comments(_read(android_dir / "app" / "build.gradle.kts"))
    proguard = _read(android_dir / "app" / "proguard-rules.pro")
    android_cmake = _read(android_dir / "app" / "src" / "main" / "cpp" / "CMakeLists.txt")
    jni_cpp = _strip_comments(
        _read(android_dir / "app" / "src" / "main" / "cpp" / "jni_audio_bridge.cpp")
    )

    kt_root = android_dir / "app" / "src" / "main" / "java" / "dev" / "tuandung222" / "edgeasr"
    controller_kt = _strip_comments(_read(kt_root / "StreamingAsrController.kt"))
    guard_kt = _strip_comments(_read(kt_root / "ThermalMemoryGuard.kt"))
    delivery_kt = _strip_comments(_read(kt_root / "ModelDeliveryManager.kt"))
    service_kt = _strip_comments(_read(kt_root / "StreamingAsrService.kt"))
    manifest_xml = _read(android_dir / "app" / "src" / "main" / "AndroidManifest.xml")

    checks: dict[str, bool] = {
        "native_spsc_lockfree_ring_buffer": (
            "std::atomic" in ring_hpp and "malloc(" not in ring_hpp and " new " not in ring_hpp
        ),
        "native_streaming_ctc_decoder": "StreamingCtcGreedyDecoder" in ctc_hpp,
        "native_16kb_linker_flags": (
            "max-page-size=16384" in native_cmake and "max-page-size=16384" in android_cmake
        ),
        "android_ndk_r27_and_flex_pages": (
            bool(_NDK_VER_RE.search(app_gradle))
            and "ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON" in app_gradle
            and "useLegacyPackaging = false" in app_gradle
        ),
        "android_sherpa_v2_16kb_aar": "sherpa-onnx-2.0.4.aar" in app_gradle,
        "android_arm64_release_and_x86_64_debug": (
            '"arm64-v8a"' in app_gradle and '"x86_64"' in app_gradle and "release" in app_gradle
        ),
        "android_no_deprecated_nnapi": (
            "NnApiDelegate" not in app_gradle and "NnApiDelegate" not in controller_kt
        ),
        "android_proguard_jni_keep_rules": (
            "native <methods>" in proguard and "com.k2fsa.sherpa.onnx" in proguard
        ),
        "android_jni_null_safe_direct_buffer": (
            "GetDirectBufferAddress" in jni_cpp
            and "buf == nullptr" in jni_cpp
            and "std::memmove" in jni_cpp
            and "std::nothrow" in jni_cpp
        ),
        "android_audiorecord_off_main_thread": (
            "AudioRecord" in controller_kt
            and "Dispatchers.IO" in controller_kt
            and "16000" in controller_kt
            and "inputFinished" in controller_kt
            and "TAIL_PADDING_SEC" in controller_kt
        ),
        "android_api34_trim_memory_and_thermal_guard": (
            "TRIM_MEMORY_BACKGROUND" in guard_kt
            and "registerComponentCallbacks" in guard_kt
            and "THERMAL_STATUS" in guard_kt
            and "level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL" not in guard_kt
        ),
        "android_sha256_atomic_model_delivery": (
            "SHA-256" in delivery_kt
            and "ATOMIC_MOVE" in delivery_kt
            and "AtomicMoveNotSupportedException" in delivery_kt
        ),
        "android_foreground_mic_service": (
            "FOREGROUND_SERVICE_MICROPHONE" in manifest_xml
            and "FOREGROUND_SERVICE_TYPE_MICROPHONE" in service_kt
            and "LocalBinder" in service_kt
        ),
    }
    return {
        "all_passed": all(checks.values()),
        "passed_count": sum(checks.values()),
        "total_checks": len(checks),
        "checks": checks,
    }


def _render_report_qmd(
    manifest: ReleaseManifest,
    dyn_parity: dict[str, float | int],
    qdq_parity: dict[str, float | int],
    audit: dict[str, object],
    thresholds: ReleaseGateThresholds,
) -> str:
    badge = "PASS" if manifest.gate_passed else "FAIL"
    checks_map = audit["checks"]
    assert isinstance(checks_map, dict)
    audit_rows = "\n".join(f"| `{k}` | {'PASS' if v else 'FAIL'} |" for k, v in checks_map.items())
    art_rows = "\n".join(
        f"| `{a['name']}` | `{a['quantization']}` | {float(a['size_bytes']) / 1024.0:.2f} KB "
        f"| `{str(a['sha256'])[:16]}...` | {'PASS' if a['gate_passed'] else 'FAIL'} |"
        for a in manifest.artifacts
    )

    def _pr(label: str, r: dict[str, float | int]) -> str:
        return (
            f"| `{label}` | {r['quant_kb']:.2f} KB | {r['compression_ratio']:.2f}× "
            f"| {r['mean_cosine_sim']:.5f} | {r['mean_kl_div']:.5f} "
            f"| {r['top1_agreement'] * 100:.2f}% | {r['ctc_seq_agreement'] * 100:.2f}% "
            f"| {r['max_cache_drift']:.5f} | {r['quant_p95_chunk_ms']:.3f} ms |"
        )

    sb = manifest.streaming_bench
    subtitle_line = (
        'subtitle: "Kiểm chứng Streaming Fbank, Stateful ONNX INT8, RTF & '
        f'Android 16 KB Audit - {manifest.run_date}"'
    )
    fbank_line = (
        f"- **Sai số Streaming vs Offline Log-Mel Fbank:** "
        f"`{manifest.fbank_stream_max_diff:.2e}` "
        f"(ngưỡng `<= {thresholds.max_fbank_stream_diff:.0e}`)"
    )
    th_line = (
        f"- **Ngưỡng Release Gate:** `RTF <= {thresholds.max_rtf}`, "
        f"`p95 <= {thresholds.max_chunk_p95_ms} ms`, `cosine >= {thresholds.min_cosine_sim}`, "
        f"`KL <= {thresholds.max_kl_div}`, `top1 >= {thresholds.min_top1_agreement * 100:.0f}%`"
    )
    audit_line = (
        f"- **Kiểm tra Native C++20 & Android:** "
        f"`{audit['passed_count']}/{audit['total_checks']}` tiêu chí PASS"
    )
    parity_header = (
        "| Mô hình | Kích thước | Tỷ lệ nén | Cosine | KL Div "
        "| Top-1 | CTC Exact | Max Cache Drift | Chunk p95 |"
    )
    lat_line = (
        f"| Chunk latency `p50 / p95 / p99` | "
        f"`{sb.chunk_p50_ms:.3f} / {sb.chunk_p95_ms:.3f} / {sb.chunk_p99_ms:.3f} ms` |"
    )
    note_line = (
        "*(Ghi chú: số đo trên CPU runner dùng để phát hiện suy giảm hiệu năng tương đối,\n"
        "không thay thế cho số đo nhiệt độ và pin trên điện thoại Android thật.)*"
    )
    date_line = (
        f"- **Ngày chạy:** `{manifest.run_date}` · "
        f"**Chuẩn trang Android:** `{manifest.page_size_bytes}` B (`16 KB`)"
    )
    return f"""---
title: "Báo cáo Release Gate tự động - Edge Streaming ASR"
{subtitle_line}
---

::: {{.callout-note}}
## Kết luận tổng thể: **{badge}**
{date_line}
{fbank_line}
{th_line}
{audit_line}
:::

## 1. Đối chiếu lượng tử hóa Stateful Streaming ONNX (kèm sai số tích lũy cache)

{parity_header}
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{_pr("streaming_dyn_uint8", dyn_parity)}
{_pr("streaming_static_qdq", qdq_parity)}

## 2. Chỉ số hiệu năng Streaming trên CPU runner (mô hình tự xây, chunk 40 ms)

| Chỉ số | Giá trị |
| --- | ---: |
| Tổng thời lượng âm thanh | `{sb.audio_duration_s:.3f} s` (`{sb.num_chunks}` chunks) |
| Tổng thời gian suy luận | `{sb.total_infer_s:.4f} s` |
| **RTF** (Real-Time Factor) | **`{sb.rtf:.5f}`** |
{lat_line}
| Peak RSS tiến trình | `{sb.peak_rss_mib:.2f} MiB` |

{note_line}

## 3. Kiểm tra lõi C++20 & Dự án Android (`native/` & `android/`)

| Tiêu chí kiểm tra | Trạng thái |
| --- | --- |
{audit_rows}

## 4. Manifest Artifacts (`release_manifest.json`)

| Artifact | Quantization | Kích thước | SHA-256 (prefix) | Gate |
| --- | --- | ---: | --- | --- |
{art_rows}

*(Báo cáo được sinh tự động bởi `python -m edge_asr.release_gate` trong CI.)*
"""


def run_release_gate(
    run_date: str,
    output_dir: Path,
    report_md: Path,
    force: bool = False,
) -> ReleaseManifest:
    """Execute end-to-end streaming ASR release gate (fail-closed)."""
    if output_dir.exists():
        if force:
            shutil.rmtree(output_dir)
        elif any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory '{output_dir}' not empty. Use --force.")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify exact causal streaming vs offline Mel-Fbank parity.
    ext = StreamingLogMelExtractor()
    wav = generate_synthetic_speech_wav(duration_sec=3.2, seed=42)
    full_feats = ext.extract_offline(wav)
    ext.reset()
    chunked = [ext.accept_waveform(wav[i : i + 2560]) for i in range(0, wav.size, 2560)]
    stream_feats = np.concatenate([c for c in chunked if c.size > 0], axis=0)
    fbank_diff = float(np.max(np.abs(full_feats[: stream_feats.shape[0]] - stream_feats)))

    # 2. Export stateful streaming ONNX model and quantize (Dynamic UINT8 + Static INT8 QDQ).
    cfg = StreamingModelConfig()
    fp32_path = output_dir / "streaming_asr_fp32.onnx"
    dyn_path = output_dir / "streaming_asr_dyn_uint8.onnx"
    qdq_path = output_dir / "streaming_asr_static_qdq.onnx"
    build_stateful_streaming_asr_onnx(fp32_path, cfg=cfg, seed=42)

    calib_seqs = [
        ext.extract_offline(generate_synthetic_speech_wav(2.4, seed=10 + i)) for i in range(3)
    ]
    eval_seqs = [
        ext.extract_offline(generate_synthetic_speech_wav(2.4, seed=100 + i)) for i in range(4)
    ]
    calib_inputs = collect_streaming_calibration_inputs(
        fp32_path, calib_seqs, chunk_frames=4, cfg=cfg
    )
    quantize_streaming_dynamic_uint8(fp32_path, dyn_path)
    quantize_streaming_static_qdq(fp32_path, qdq_path, calib_inputs)

    dyn_parity = evaluate_streaming_quant_parity(
        fp32_path, dyn_path, eval_seqs, chunk_frames=4, cfg=cfg
    )
    qdq_parity = evaluate_streaming_quant_parity(
        fp32_path, qdq_path, eval_seqs, chunk_frames=4, cfg=cfg
    )

    # 3. Streaming RTF benchmark using Dynamic UINT8 engine (chunk_frames=4 -> 40 ms audio/chunk).
    eng = StatefulOnnxStreamingEngine(dyn_path, cfg=cfg)
    tracker = StreamingLatencyTracker()
    for seq in eval_seqs:
        eng.reset()
        for start in range(0, seq.shape[0], 4):
            chunk = seq[start : start + 4]
            if chunk.shape[0] == 0:
                continue
            _, lat_ms = eng.step(chunk)
            tracker.record_chunk(audio_s=chunk.shape[0] * 0.01, infer_ms=lat_ms)
    bench = tracker.summarize()

    thresholds = ReleaseGateThresholds()
    dyn_gate = evaluate_streaming_gate(
        cosine_sim=float(dyn_parity["mean_cosine_sim"]),
        kl_div=float(dyn_parity["mean_kl_div"]),
        top1_agreement=float(dyn_parity["top1_agreement"]),
        model_size_mb=float(dyn_parity["quant_kb"]) / 1024.0,
        chunk_p95_ms=bench.chunk_p95_ms,
        rtf=bench.rtf,
        fbank_diff=fbank_diff,
        thresholds=thresholds,
    )
    qdq_gate = evaluate_streaming_gate(
        cosine_sim=float(qdq_parity["mean_cosine_sim"]),
        kl_div=float(qdq_parity["mean_kl_div"]),
        top1_agreement=float(qdq_parity["top1_agreement"]),
        model_size_mb=float(qdq_parity["quant_kb"]) / 1024.0,
        chunk_p95_ms=float(qdq_parity["quant_p95_chunk_ms"]),
        rtf=bench.rtf,
        fbank_diff=fbank_diff,
        thresholds=thresholds,
    )
    audit = validate_native_and_android_project(get_native_dir(), get_android_dir())
    manifest = ReleaseManifest(
        run_date=run_date,
        android_audit_passed=bool(audit["all_passed"]),
        gate_passed=bool(dyn_gate.passed and qdq_gate.passed and audit["all_passed"]),
        fbank_stream_max_diff=fbank_diff,
        streaming_bench=bench,
        artifacts=[
            {
                "name": "streaming_asr_dyn_uint8",
                "filename": dyn_path.name,
                "quantization": "dynamic_uint8",
                "size_bytes": dyn_path.stat().st_size,
                "sha256": sha256_file(dyn_path),
                "gate_passed": dyn_gate.passed,
            },
            {
                "name": "streaming_asr_static_qdq",
                "filename": qdq_path.name,
                "quantization": "static_int8_qdq",
                "size_bytes": qdq_path.stat().st_size,
                "sha256": sha256_file(qdq_path),
                "gate_passed": qdq_gate.passed,
            },
        ],
    )
    _atomic_write_text(
        output_dir / "release_manifest.json",
        json.dumps(manifest.model_dump(), indent=2) + "\n",
    )
    _atomic_write_text(
        report_md,
        _render_report_qmd(manifest, dyn_parity, qdq_parity, audit, thresholds),
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fail-closed Streaming ASR Release Gate.")
    parser.add_argument("--run-date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/release-gate"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/latest-release-gate.qmd"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = run_release_gate(args.run_date, args.output_dir, args.report_md, force=args.force)
    print(
        f"Release Gate complete | gate_passed={manifest.gate_passed} "
        f"| android_audit={manifest.android_audit_passed} "
        f"| rtf={manifest.streaming_bench.rtf:.5f} "
        f"| p95={manifest.streaming_bench.chunk_p95_ms:.3f} ms"
    )
    if not manifest.gate_passed:
        print("ERROR: Streaming ASR Release Gate failed (fail-closed).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
