#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace edge_asr {

// Stateful streaming greedy CTC decoder that collapses duplicate tokens
// across arbitrary chunk boundaries without reallocating per frame.
class StreamingCtcGreedyDecoder {
public:
    explicit StreamingCtcGreedyDecoder(std::int32_t blank_id = 0) noexcept
        : blank_id_(blank_id), prev_token_(blank_id) {}

    void reset() noexcept { prev_token_ = blank_id_; }

    void decode_chunk(
        const float* logits,
        std::size_t num_frames,
        std::size_t vocab_size,
        std::vector<std::int32_t>& out_tokens) {
        if (logits == nullptr || num_frames == 0 || vocab_size == 0) {
            return;
        }
        for (std::size_t t = 0; t < num_frames; ++t) {
            const float* frame = logits + (t * vocab_size);
            std::int32_t best_id = 0;
            float best_val = frame[0];
            for (std::size_t v = 1; v < vocab_size; ++v) {
                if (frame[v] > best_val) {
                    best_val = frame[v];
                    best_id = static_cast<std::int32_t>(v);
                }
            }
            if (best_id != blank_id_ && best_id != prev_token_) {
                out_tokens.push_back(best_id);
            }
            prev_token_ = best_id;
        }
    }

private:
    const std::int32_t blank_id_;
    std::int32_t prev_token_;
};

}  // namespace edge_asr
