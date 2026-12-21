package dev.tuandung222.edgeasr

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong

/**
 * Lock-free Kotlin wrapper around the C++20 SPSC audio ring buffer.
 * Uses separate producer/consumer DirectByteBuffers so push() and pop()
 * run concurrently with zero mutex contention.
 */
class NativeAudioRingBridge(capacitySamples: Int = 32768) : AutoCloseable {
    private val handle = AtomicLong(nativeCreate(capacitySamples))
    private val pushScratch: ByteBuffer = ByteBuffer
        .allocateDirect(capacitySamples * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
    private val popScratch: ByteBuffer = ByteBuffer
        .allocateDirect(capacitySamples * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())

    val osPageSizeBytes: Long
        get() = nativeGetPageSize()

    val droppedSamples: Long
        get() {
            val ptr = handle.get()
            return if (ptr == 0L) 0L else nativeDroppedSamples(ptr)
        }

    fun reset() {
        val ptr = handle.get()
        if (ptr != 0L) nativeReset(ptr)
    }

    /** Producer thread only — lock-free against pop(). */
    fun push(samples: FloatArray, count: Int = samples.size): Int {
        val ptr = handle.get()
        if (ptr == 0L || count <= 0) return 0
        val n = minOf(count, pushScratch.capacity() / Float.SIZE_BYTES)
        pushScratch.clear()
        pushScratch.asFloatBuffer().put(samples, 0, n)
        return nativePushDirect(ptr, pushScratch, n)
    }

    /** Consumer thread only — lock-free against push(). */
    fun pop(out: FloatArray, maxSamples: Int = out.size): Int {
        val ptr = handle.get()
        if (ptr == 0L || maxSamples <= 0) return 0
        val n = minOf(maxSamples, popScratch.capacity() / Float.SIZE_BYTES)
        popScratch.clear()
        val read = nativePopDirect(ptr, popScratch, n)
        if (read > 0) {
            popScratch.asFloatBuffer().get(out, 0, read)
        }
        return maxOf(read, 0)
    }

    /** Caller must ensure producer/consumer coroutines have joined before close(). */
    override fun close() {
        val ptr = handle.getAndSet(0L)
        if (ptr != 0L) {
            nativeDestroy(ptr)
        }
    }

    private external fun nativeCreate(capacitySamples: Int): Long
    private external fun nativeDestroy(handlePtr: Long)
    private external fun nativePushDirect(handlePtr: Long, directBuf: ByteBuffer, count: Int): Int
    private external fun nativePopDirect(handlePtr: Long, directBuf: ByteBuffer, maxSamples: Int): Int
    private external fun nativeDroppedSamples(handlePtr: Long): Long
    private external fun nativeReset(handlePtr: Long)
    private external fun nativeGetPageSize(): Long

    companion object {
        init {
            System.loadLibrary("edge_asr_jni")
        }
    }
}
