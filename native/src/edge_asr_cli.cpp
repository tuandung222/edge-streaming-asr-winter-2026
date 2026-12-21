#include "edge_asr/ctc_decoder.hpp"
#include "edge_asr/ring_buffer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

int main() {
    long page_size = 0;
#if defined(__unix__) || defined(__APPLE__)
    page_size = sysconf(_SC_PAGESIZE);
#endif

    // 1. Real 2-thread concurrent SPSC stress test over 16.0s @ 16 kHz
    //    (256,000 samples wrapping a 4,096-capacity ring buffer >62x concurrently).
    constexpr std::size_t kSampleRate = 16000;
    constexpr std::size_t kChunk = 2560;  // 160 ms
    constexpr std::size_t kTotalChunks = 100;
    constexpr std::size_t kTotalSamples = kChunk * kTotalChunks;
    edge_asr::SpscAudioRingBuffer ring(4096);

    std::atomic<bool> producer_done{false};
    const auto t0 = std::chrono::steady_clock::now();

    std::thread producer([&]() {
        std::vector<float> tx(kChunk, 0.0f);
        std::size_t sample_cursor = 0;
        for (std::size_t c = 0; c < kTotalChunks; ++c) {
            for (std::size_t i = 0; i < kChunk; ++i) {
                const double idx = static_cast<double>(sample_cursor + i);
                tx[i] = static_cast<float>(std::sin(idx * 0.05));
            }
            std::size_t offset = 0;
            while (offset < kChunk) {
                const std::size_t avail_space = ring.free_space();
                if (avail_space == 0) {
                    std::this_thread::yield();
                    continue;
                }
                const std::size_t req = std::min(kChunk - offset, avail_space);
                const std::size_t wrote = ring.push(tx.data() + offset, req);
                offset += wrote;
            }
            sample_cursor += kChunk;
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::vector<float> rx(kChunk, 0.0f);
    std::size_t consumed = 0;
    double max_err = 0.0;
    while (consumed < kTotalSamples) {
        const std::size_t want = std::min(kChunk, kTotalSamples - consumed);
        const std::size_t got = ring.pop(rx.data(), want);
        if (got == 0) {
            if (producer_done.load(std::memory_order_acquire) && ring.available() == 0) {
                break;
            }
            std::this_thread::yield();
            continue;
        }
        for (std::size_t i = 0; i < got; ++i) {
            const float expected =
                static_cast<float>(std::sin(static_cast<double>(consumed + i) * 0.05));
            max_err = std::max(max_err, static_cast<double>(std::fabs(expected - rx[i])));
        }
        consumed += got;
    }
    producer.join();

    // 2. Verify cross-chunk CTC repeat collapse: [1,1] | [0,1] | [2,2] -> [1,1,2].
    constexpr std::size_t kVocab = 4;
    const std::vector<std::int32_t> argmax_seq = {1, 1, 0, 1, 2, 2};
    std::vector<float> logits(argmax_seq.size() * kVocab, -2.0f);
    for (std::size_t t = 0; t < argmax_seq.size(); ++t) {
        logits[t * kVocab + static_cast<std::size_t>(argmax_seq[t])] = 5.0f;
    }

    edge_asr::StreamingCtcGreedyDecoder decoder(0);
    std::vector<std::int32_t> emitted;
    emitted.reserve(8);
    decoder.decode_chunk(logits.data(), 2, kVocab, emitted);
    decoder.decode_chunk(logits.data() + 2 * kVocab, 2, kVocab, emitted);
    decoder.decode_chunk(logits.data() + 4 * kVocab, 2, kVocab, emitted);

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double audio_s = static_cast<double>(kTotalSamples) / static_cast<double>(kSampleRate);
    const double rtf = elapsed_s / audio_s;

    const bool ctc_ok = (emitted.size() == 3 && emitted[0] == 1 && emitted[1] == 1 && emitted[2] == 2);
    const bool ring_ok =
        (consumed == kTotalSamples && ring.dropped_samples() == 0 && max_err < 1e-6);
    const bool ok = ctc_ok && ring_ok;

    std::printf(
        "edge_asr_cli | page_size=%ld | rtf=%.6f | max_err=%.2e | drops=%llu | ctc_ok=%d | status=%s\n",
        page_size,
        rtf,
        max_err,
        static_cast<unsigned long long>(ring.dropped_samples()),
        ctc_ok ? 1 : 0,
        ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
