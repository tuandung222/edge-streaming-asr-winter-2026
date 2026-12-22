# Edge Streaming ASR (`winter-2026`) - macOS · Linux · Android

Dự án thực chiến triển khai **Streaming Automatic Speech Recognition (ASR)** ngay trên thiết bị biên (**macOS, Linux và Android 16 KB**) kết hợp trọn vẹn **3 hướng tiếp cận** trong một repository duy nhất:

- **Hướng A (Production Prototype):** Chạy thật **`sherpa-onnx` (`v2.0.4`)** với 4 lựa chọn mô hình - nổi bật nhất là **`g-group-ai-lab/gipformer1.5-68M-rnnt-streaming`** (`~69 MiB` INT8, chunk `640 ms`, true streaming tiếng Việt, `CC BY-NC 4.0`), **`zipformer-vi-30M-int8`** (`~32 MiB` + `2.2 MiB` Silero VAD v5, `Apache-2.0`), *True Chunk-wise Streaming đa ngữ* (`247 MB`) và *English `20M`* (`102 MB`) - kèm bộ tải tự động kiểm chứng **`SHA-256`**.
- **Hướng B (From-Scratch Deep Systems):** Tự xây mô hình **Causal Depthwise-Conv + Rolling KV-Cache Attention** có các tensor trạng thái tường minh, xuất **ONNX IR=9 opset=17**, lượng tử hóa **Dynamic UINT8 & Static INT8 QDQ**, cài đặt **CTC Greedy / Prefix Beam / RNN-T Greedy Decoder**, và lõi **C++20 lock-free SPSC Ring Buffer** dùng chung cho macOS, Linux & Android NDK r27+.
- **Hướng C (Hybrid Benchmark, Release Gate & Android APK):** Đo lường **RTF, Chunk Latency (`p50/p95/p99`), First-Token & Endpoint Latency, Peak RSS, WER/CER chuẩn tiếng Việt NFC**, pipeline CI **fail-closed** (`exit 1` nếu không đạt), và **Android App (Kotlin + Jetpack Compose + NDK 16 KB)** tự động build ra file **`app-debug.apk`** trên GitHub Actions.

- **Website (GitHub Pages):** https://tuandung222.github.io/edge-streaming-asr-winter-2026/
- **Báo cáo Release Gate tự động:** https://tuandung222.github.io/edge-streaming-asr-winter-2026/reports/latest-release-gate.html
- **Tác giả:** `tuandung222`

## Cấu trúc thư mục

```text
edge-streaming-asr-winter-2026/
├── src/edge_asr/                  # Toolkit Python 3.12 (benchmark, service, client, plotting, ...)
├── deploy/                        # Mẫu triển khai systemd, launchd, Dockerfile & Web client demo
├── scripts/export_pytorch_streaming.py  # Tham chiếu PyTorch -> torch.onnx.export stateful
├── native/                        # Lõi C++20 + C ABI shared library (libedge_asr_capi) + CLI
├── android/                       # Ứng dụng & ForegroundService Android (Compose + sherpa-onnx v2.0.4 + 16 KB)
├── labs/                          # 3 bài lab chạy độc lập trên CPU
├── docs/ & reports/               # Tài liệu kỹ thuật Quarto + báo cáo Release Gate tự động
├── tests/                         # Unit tests + biên dịch/chạy C++20 thật + kiểm tra docs/hygiene
└── .github/workflows/             # ci-python-cpp (macOS+Linux), build-android-apk (16 KB), deploy-docs
```

## Chạy nhanh trên macOS & Linux

```bash
uv sync
make lint          # ruff check + ruff format --check
make test          # pytest (Python + C++20 CLI + docs chunks + hygiene guards)
make native        # Build & chạy thật binary C++20 edge_asr_cli
make labs          # Chạy 3 bài lab độc lập
make release-gate  # Chạy Release Gate (fail-closed) & sinh reports/latest-release-gate.qmd
```

### Chạy thử thật `Gipformer 1.5` (`~69 MiB` INT8, True Streaming Tiếng Việt)

```bash
# Lưu ý: sherpa-onnx >= 1.13 tách libonnxruntime sang sherpa-onnx-core (cần khai báo cả 2 với uv)
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr download gipformer1.5-68m-vi-streaming-int8 --dest models
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr download gipformer-sample-1 --dest models
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr stream-wav \
  --model gipformer1.5-68m-vi-streaming-int8 --models-dir models \
  --wav models/gipformer_audio1.wav --chunk-ms 100 --threads 2
```

### Chạy thử thật `zipformer-vi-30M-int8` (`~32 MiB`, `Apache-2.0` + Silero VAD v5)

```bash
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr download vi-zipformer-30m-int8 --dest models
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr download silero-vad-v5 --dest models
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr download sample-vi-wav --dest models
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr stream-wav \
  --model vi-zipformer-30m-int8 --models-dir models --wav models/vi.wav
```

### Thu microphone trực tiếp (macOS / Linux)

```bash
uv run --with sherpa-onnx --with sherpa-onnx-core --with sounddevice edge-asr stream-mic \
  --model gipformer1.5-68m-vi-streaming-int8 --models-dir models --max-seconds 20
```

### Chạy Benchmark Harness & Local WebSocket/HTTP Service

```bash
# 1. Quét tham số chunk_ms x threads x concurrency (xuất JSON, Markdown & biểu đồ Pareto)
uv run edge-asr benchmark --chunks-ms 80,160,320 --threads 1,2 --concurrency 1,2

# 2. Mở Local Streaming ASR Daemon (127.0.0.1:8765) để Web/App/Voice Agent gọi chung 1 model
uv run --with sherpa-onnx --with sherpa-onnx-core edge-asr serve \
  --backend sherpa --model gipformer1.5-68m-vi-streaming-int8 --models-dir models \
  --max-streams 4 --api-key "change-me-local-token"

# 3. Gọi thử qua client SDK (hoặc mở deploy/web_client_demo.html)
uv run edge-asr client-stream --url ws://127.0.0.1:8765/v1/asr/stream \
  --wav models/gipformer_audio1.wav --api-key "change-me-local-token"
```

## Build Android APK (`16 KB` Page Size)

1. Mở thư mục `android/` trong **Android Studio** (SDK 35, NDK `27.2.12479018`, CMake `3.22.1`), hoặc để **GitHub Actions** (`Build Android APK`) tự động build và tải artifact **`edge-streaming-asr-debug-apk`**.
2. Toàn bộ thư viện `lib/arm64-v8a/*.so` bên trong APK đều được kiểm chứng căn chỉnh trang nhớ `16 KB` (`0x4000`) bằng `llvm-readelf -lW` ngay trong CI.

## Lưu ý & Tuyên bố miễn trừ (Disclaimer)

> Toàn bộ nội dung trong repository này được tổng hợp và hệ thống hóa từ các tài liệu học thuật (academic papers), mã nguồn mở và tài liệu kỹ thuật công khai của **cộng đồng Open-source Academic**, phục vụ mục đích học tập và nghiên cứu. Dự án này **không thuộc về, không đại diện cho và không liên kết với bất kỳ tổ chức hay doanh nghiệp nào**.
