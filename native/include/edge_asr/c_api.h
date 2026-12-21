#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define EDGE_ASR_API __declspec(dllexport)
#else
#define EDGE_ASR_API __attribute__((visibility("default")))
#endif

typedef struct EdgeAsrRingHandle EdgeAsrRingHandle;
typedef struct EdgeAsrCtcHandle EdgeAsrCtcHandle;

EDGE_ASR_API EdgeAsrRingHandle* edge_asr_ring_create(size_t capacity_samples);
EDGE_ASR_API void edge_asr_ring_destroy(EdgeAsrRingHandle* handle);
EDGE_ASR_API size_t edge_asr_ring_push(
    EdgeAsrRingHandle* handle, const float* samples, size_t count);
EDGE_ASR_API size_t edge_asr_ring_pop(
    EdgeAsrRingHandle* handle, float* out_samples, size_t max_count);
EDGE_ASR_API size_t edge_asr_ring_available(const EdgeAsrRingHandle* handle);
EDGE_ASR_API size_t edge_asr_ring_free_space(const EdgeAsrRingHandle* handle);
EDGE_ASR_API uint64_t edge_asr_ring_dropped(const EdgeAsrRingHandle* handle);
EDGE_ASR_API void edge_asr_ring_reset(EdgeAsrRingHandle* handle);

EDGE_ASR_API EdgeAsrCtcHandle* edge_asr_ctc_create(int32_t blank_id);
EDGE_ASR_API void edge_asr_ctc_destroy(EdgeAsrCtcHandle* handle);
EDGE_ASR_API void edge_asr_ctc_reset(EdgeAsrCtcHandle* handle);
/* Returns number of newly emitted tokens written into out_tokens (up to out_capacity). */
EDGE_ASR_API size_t edge_asr_ctc_decode_chunk(
    EdgeAsrCtcHandle* handle,
    const float* logits,
    size_t num_frames,
    size_t vocab_size,
    int32_t* out_tokens,
    size_t out_capacity);

EDGE_ASR_API int64_t edge_asr_page_size_bytes(void);

#ifdef __cplusplus
}
#endif
