#include "edge_asr/ring_buffer.hpp"

#include <jni.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <new>

namespace {

struct AudioBridgeHandle {
    edge_asr::SpscAudioRingBuffer ring;
    explicit AudioBridgeHandle(std::size_t capacity) : ring(capacity) {}
};

bool IsFloatAligned(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) % alignof(float)) == 0;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativeCreate(
    JNIEnv*,
    jobject,
    jint capacity_samples) {
    if (capacity_samples <= 0) {
        return 0L;
    }
    auto* handle = new (std::nothrow) AudioBridgeHandle(static_cast<std::size_t>(capacity_samples));
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT void JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativeDestroy(
    JNIEnv*,
    jobject,
    jlong handle_ptr) {
    auto* handle = reinterpret_cast<AudioBridgeHandle*>(handle_ptr);
    delete handle;
}

JNIEXPORT jint JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativePushDirect(
    JNIEnv* env,
    jobject,
    jlong handle_ptr,
    jobject direct_buf,
    jint sample_count) {
    auto* handle = reinterpret_cast<AudioBridgeHandle*>(handle_ptr);
    if (handle == nullptr || sample_count <= 0) {
        return -1;
    }
    if (direct_buf == nullptr) {
        return -2;
    }
    void* raw = env->GetDirectBufferAddress(direct_buf);
    jlong cap_bytes = env->GetDirectBufferCapacity(direct_buf);
    if (raw == nullptr || cap_bytes <= 0) {
        return -3;
    }
    const std::size_t req_bytes = static_cast<std::size_t>(sample_count) * sizeof(float);
    if (static_cast<std::size_t>(cap_bytes) < req_bytes || !IsFloatAligned(raw)) {
        return -4;
    }
    const std::size_t written = handle->ring.push(
        reinterpret_cast<const float*>(raw), static_cast<std::size_t>(sample_count));
    return static_cast<jint>(written);
}

JNIEXPORT jint JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativePopDirect(
    JNIEnv* env,
    jobject,
    jlong handle_ptr,
    jobject direct_buf,
    jint max_samples) {
    auto* handle = reinterpret_cast<AudioBridgeHandle*>(handle_ptr);
    if (handle == nullptr || max_samples <= 0) {
        return -1;
    }
    if (direct_buf == nullptr) {
        return -2;
    }
    void* raw = env->GetDirectBufferAddress(direct_buf);
    jlong cap_bytes = env->GetDirectBufferCapacity(direct_buf);
    if (raw == nullptr || cap_bytes <= 0) {
        return -3;
    }
    const std::size_t req_bytes = static_cast<std::size_t>(max_samples) * sizeof(float);
    if (static_cast<std::size_t>(cap_bytes) < req_bytes || !IsFloatAligned(raw)) {
        return -4;
    }
    // Copy out safely with std::memmove in case caller reuses overlapping direct regions.
    float staging[256];
    std::size_t remaining = static_cast<std::size_t>(max_samples);
    std::size_t total_read = 0;
    auto* dst = reinterpret_cast<float*>(raw);
    while (remaining > 0) {
        const std::size_t batch = remaining < 256 ? remaining : 256;
        const std::size_t got = handle->ring.pop(staging, batch);
        if (got == 0) {
            break;
        }
        std::memmove(dst + total_read, staging, got * sizeof(float));
        total_read += got;
        remaining -= got;
        if (got < batch) {
            break;
        }
    }
    return static_cast<jint>(total_read);
}

JNIEXPORT jlong JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativeDroppedSamples(
    JNIEnv*,
    jobject,
    jlong handle_ptr) {
    auto* handle = reinterpret_cast<AudioBridgeHandle*>(handle_ptr);
    if (handle == nullptr) {
        return 0L;
    }
    return static_cast<jlong>(handle->ring.dropped_samples());
}

JNIEXPORT void JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativeReset(
    JNIEnv*,
    jobject,
    jlong handle_ptr) {
    auto* handle = reinterpret_cast<AudioBridgeHandle*>(handle_ptr);
    if (handle != nullptr) {
        handle->ring.reset();
    }
}

JNIEXPORT jlong JNICALL
Java_dev_tuandung222_edgeasr_NativeAudioRingBridge_nativeGetPageSize(JNIEnv*, jobject) {
    return static_cast<jlong>(sysconf(_SC_PAGESIZE));
}

}  // extern "C"
