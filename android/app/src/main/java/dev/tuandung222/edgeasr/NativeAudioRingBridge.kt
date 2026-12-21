package dev.tuandung222.edgeasr

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Kotlin wrapper around the lock-free C++20 SPSC audio ring buffer (zero-copy DirectByteBuffer).
 */
class NativeAudioRingBridge(capacitySamples: Int = 32768) : AutoCloseable {
    private var handle: Long = nativeCreate(capacitySamples)
    private val scratch: ByteBuffer = ByteBuffer
        .allocateDirect(capacitySamples * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())

    val osPageSizeBytes: Long
        get() = nativeGetPageSize()

    @Synchronized
    fun push(samples: FloatArray, count: Int = samples.size): Int {
        if (handle == 0L || count <= 0) return 0
        val n = minOf(count, scratch.capacity() / Float.SIZE_BYTES)
        scratch.clear()
        scratch.asFloatBuffer().put(samples, 0, n)
        return nativePushDirect(handle, scratch, n)
    }

    @Synchronized
    fun pop(out: FloatArray, maxSamples: Int = out.size): Int {
        if (handle == 0L || maxSamples <= 0) return 0
        val n = minOf(maxSamples, scratch.capacity() / Float.SIZE_BYTES)
        scratch.clear()
        val read = nativePopDirect(handle, scratch, n)
        if (read > 0) {
            scratch.asFloatBuffer().get(out, 0, read)
        }
        return maxOf(read, 0)
    }

    @Synchronized
    override fun close() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }

    private external fun nativeCreate(capacitySamples: Int): Long
    private external fun nativeDestroy(handlePtr: Long)
    private external fun nativePushDirect(handlePtr: Long, directBuf: ByteBuffer, count: Int): Int
    private external fun nativePopDirect(handlePtr: Long, directBuf: ByteBuffer, maxSamples: Int): Int
    private external fun nativeGetPageSize(): Long

    companion object {
        init {
            System.loadLibrary("edge_asr_jni")
        }
    }
}
