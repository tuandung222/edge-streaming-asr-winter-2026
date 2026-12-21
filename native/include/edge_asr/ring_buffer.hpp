#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace edge_asr {

// Lock-free Single-Producer Single-Consumer (SPSC) float32 PCM ring buffer.
// Safe for real-time audio callbacks (AudioRecord / CoreAudio / ALSA):
// zero heap allocation and zero mutex locking inside push() / pop().
class SpscAudioRingBuffer {
public:
    explicit SpscAudioRingBuffer(std::size_t capacity_samples)
        : capacity_(next_pow2(capacity_samples < 2 ? 2 : capacity_samples)),
          mask_(capacity_ - 1),
          buffer_(capacity_, 0.0f) {}

    std::size_t capacity() const noexcept { return capacity_; }

    std::size_t available() const noexcept {
        const std::size_t w = write_idx_.load(std::memory_order_acquire);
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);
        return w - r;
    }

    // Producer thread only: conservative lower bound on writable space.
    std::size_t free_space() const noexcept {
        const std::size_t w = write_idx_.load(std::memory_order_relaxed);
        const std::size_t r = read_idx_.load(std::memory_order_acquire);
        return capacity_ - (w - r);
    }

    std::uint64_t dropped_samples() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }

    void reset() noexcept {
        read_idx_.store(0, std::memory_order_relaxed);
        write_idx_.store(0, std::memory_order_relaxed);
        dropped_.store(0, std::memory_order_relaxed);
    }

    // Producer thread only: returns number of samples written.
    std::size_t push(const float* data, std::size_t count) noexcept {
        if (data == nullptr || count == 0) {
            return 0;
        }
        const std::size_t w = write_idx_.load(std::memory_order_relaxed);
        const std::size_t r = read_idx_.load(std::memory_order_acquire);
        const std::size_t free_space = capacity_ - (w - r);
        const std::size_t to_write = std::min(count, free_space);
        if (to_write < count) {
            dropped_.fetch_add(count - to_write, std::memory_order_relaxed);
        }
        for (std::size_t i = 0; i < to_write; ++i) {
            buffer_[(w + i) & mask_] = data[i];
        }
        write_idx_.store(w + to_write, std::memory_order_release);
        return to_write;
    }

    // Consumer thread only: returns number of samples read.
    std::size_t pop(float* out, std::size_t count) noexcept {
        if (out == nullptr || count == 0) {
            return 0;
        }
        const std::size_t r = read_idx_.load(std::memory_order_relaxed);
        const std::size_t w = write_idx_.load(std::memory_order_acquire);
        const std::size_t avail = w - r;
        const std::size_t to_read = std::min(count, avail);
        for (std::size_t i = 0; i < to_read; ++i) {
            out[i] = buffer_[(r + i) & mask_];
        }
        read_idx_.store(r + to_read, std::memory_order_release);
        return to_read;
    }

private:
    static std::size_t next_pow2(std::size_t v) noexcept {
        std::size_t p = 1;
        while (p < v) {
            p <<= 1;
        }
        return p;
    }

    const std::size_t capacity_;
    const std::size_t mask_;
    std::vector<float> buffer_;
    alignas(64) std::atomic<std::size_t> read_idx_{0};
    alignas(64) std::atomic<std::size_t> write_idx_{0};
    std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace edge_asr
