#include "edge_asr/c_api.h"

#include "edge_asr/ctc_decoder.hpp"
#include "edge_asr/ring_buffer.hpp"

#include <algorithm>
#include <new>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

struct EdgeAsrRingHandle {
    edge_asr::SpscAudioRingBuffer ring;
    explicit EdgeAsrRingHandle(size_t capacity) : ring(capacity) {}
};

struct EdgeAsrCtcHandle {
    edge_asr::StreamingCtcGreedyDecoder decoder;
    explicit EdgeAsrCtcHandle(int32_t blank_id) : decoder(blank_id) {}
};

extern "C" {

EdgeAsrRingHandle* edge_asr_ring_create(size_t capacity_samples) {
    return new (std::nothrow) EdgeAsrRingHandle(capacity_samples);
}

void edge_asr_ring_destroy(EdgeAsrRingHandle* handle) {
    delete handle;
}

size_t edge_asr_ring_push(EdgeAsrRingHandle* handle, const float* samples, size_t count) {
    if (handle == nullptr || samples == nullptr || count == 0) {
        return 0;
    }
    return handle->ring.push(samples, count);
}

size_t edge_asr_ring_pop(EdgeAsrRingHandle* handle, float* out_samples, size_t max_count) {
    if (handle == nullptr || out_samples == nullptr || max_count == 0) {
        return 0;
    }
    return handle->ring.pop(out_samples, max_count);
}

size_t edge_asr_ring_available(const EdgeAsrRingHandle* handle) {
    return handle == nullptr ? 0 : handle->ring.available();
}

size_t edge_asr_ring_free_space(const EdgeAsrRingHandle* handle) {
    return handle == nullptr ? 0 : handle->ring.free_space();
}

uint64_t edge_asr_ring_dropped(const EdgeAsrRingHandle* handle) {
    return handle == nullptr ? 0 : handle->ring.dropped_samples();
}

void edge_asr_ring_reset(EdgeAsrRingHandle* handle) {
    if (handle != nullptr) {
        handle->ring.reset();
    }
}

EdgeAsrCtcHandle* edge_asr_ctc_create(int32_t blank_id) {
    return new (std::nothrow) EdgeAsrCtcHandle(blank_id);
}

void edge_asr_ctc_destroy(EdgeAsrCtcHandle* handle) {
    delete handle;
}

void edge_asr_ctc_reset(EdgeAsrCtcHandle* handle) {
    if (handle != nullptr) {
        handle->decoder.reset();
    }
}

size_t edge_asr_ctc_decode_chunk(
    EdgeAsrCtcHandle* handle,
    const float* logits,
    size_t num_frames,
    size_t vocab_size,
    int32_t* out_tokens,
    size_t out_capacity) {
    if (handle == nullptr || logits == nullptr || out_tokens == nullptr || out_capacity == 0) {
        return 0;
    }
    try {
        std::vector<int32_t> tmp;
        tmp.reserve(std::min<size_t>(num_frames, out_capacity));
        handle->decoder.decode_chunk(logits, num_frames, vocab_size, tmp);
        const size_t n = std::min(tmp.size(), out_capacity);
        for (size_t i = 0; i < n; ++i) {
            out_tokens[i] = tmp[i];
        }
        return n;
    } catch (...) {
        return 0;
    }
}

int64_t edge_asr_page_size_bytes(void) {
#if defined(__unix__) || defined(__APPLE__)
    return static_cast<int64_t>(sysconf(_SC_PAGESIZE));
#else
    return 4096;
#endif
}

}  // extern "C"
