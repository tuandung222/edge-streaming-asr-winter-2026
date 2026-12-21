package dev.tuandung222.edgeasr

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Process
import com.k2fsa.sherpa.onnx.EndpointConfig
import com.k2fsa.sherpa.onnx.EndpointRule
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

enum class AsrMode(val label: String) {
    TRUE_STREAMING_GIPFORMER("Gipformer 1.5 Streaming (68M INT8)"),
    VAD_SEGMENTED_VI_30M("Zipformer Vi-30M + Silero VAD"),
}

data class AsrUiState(
    val mode: AsrMode = AsrMode.TRUE_STREAMING_GIPFORMER,
    val isRecording: Boolean = false,
    val statusText: String = "Sẵn sàng",
    val partialText: String = "",
    val finalSegments: List<String> = emptyList(),
    val lastChunkMs: Double = 0.0,
    val rtf: Double = 0.0,
    val droppedSamples: Long = 0L,
    val thermalStatus: Int = 0,
    val pageSizeBytes: Long = 0L,
)

/**
 * Coordinates 16 kHz AudioRecord capture via a true 2-coroutine lock-free SPSC pipeline:
 * - Producer coroutine (Dispatchers.IO, URGENT_AUDIO): reads PCM16 and pushes into C++20 ring buffer.
 * - Consumer coroutine (Dispatchers.Default): pops chunks and runs sherpa-onnx v2.0.4 inference.
 */
class StreamingAsrController(
    private val modelsRoot: File,
) : AutoCloseable {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val ringBridge = NativeAudioRingBridge(capacitySamples = 32768)
    private val modelLock = Any()
    private var captureJob: Job? = null
    private var onlineRecognizer: OnlineRecognizer? = null
    private var offlineRecognizer: OfflineRecognizer? = null
    private var vad: Vad? = null

    private val _uiState = MutableStateFlow(
        AsrUiState(pageSizeBytes = ringBridge.osPageSizeBytes),
    )
    val uiState: StateFlow<AsrUiState> = _uiState.asStateFlow()

    fun getModelsRoot(): File = modelsRoot
    fun getGipformerDir(): File = File(modelsRoot, "gipformer1.5-68m-vi-streaming-int8")
    fun getVi30mDir(): File = File(modelsRoot, "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09")
    fun getSileroVadFile(): File = File(modelsRoot, "silero_vad_v5.onnx")

    fun setMode(mode: AsrMode) {
        if (_uiState.value.isRecording) return
        _uiState.update { it.copy(mode = mode, statusText = "Đã chọn: ${mode.label}") }
    }

    fun updateThermalStatus(status: Int) {
        _uiState.update { it.copy(thermalStatus = status) }
    }

    fun updateStatus(message: String) {
        _uiState.update { it.copy(statusText = message) }
    }

    private fun ensureOnlineRecognizer(modelDir: File): OnlineRecognizer = synchronized(modelLock) {
        onlineRecognizer?.let { return it }
        val cfg = OnlineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = File(modelDir, "encoder.int8.onnx").absolutePath,
                    decoder = File(modelDir, "decoder.int8.onnx").absolutePath,
                    joiner = File(modelDir, "joiner.int8.onnx").absolutePath,
                ),
                tokens = File(modelDir, "tokens.txt").absolutePath,
                numThreads = 2,
                provider = "cpu",
                modelType = "zipformer",
            ),
            endpointConfig = EndpointConfig(
                rule1 = EndpointRule(false, 2.4f, 0.0f),
                rule2 = EndpointRule(true, 1.2f, 0.0f),
                rule3 = EndpointRule(false, 0.0f, 20.0f),
            ),
            enableEndpoint = true,
            decodingMethod = "greedy_search",
        )
        return OnlineRecognizer(assetManager = null, config = cfg).also { onlineRecognizer = it }
    }

    private fun ensureOfflineWithVad(modelDir: File, vadFile: File): Pair<OfflineRecognizer, Vad> =
        synchronized(modelLock) {
            val rec = offlineRecognizer ?: OfflineRecognizer(
                assetManager = null,
                config = OfflineRecognizerConfig(
                    featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
                    modelConfig = OfflineModelConfig(
                        transducer = OfflineTransducerModelConfig(
                            encoder = File(modelDir, "encoder.int8.onnx").absolutePath,
                            decoder = File(modelDir, "decoder.onnx").absolutePath,
                            joiner = File(modelDir, "joiner.int8.onnx").absolutePath,
                        ),
                        tokens = File(modelDir, "tokens.txt").absolutePath,
                        numThreads = 2,
                        provider = "cpu",
                        modelType = "transducer",
                    ),
                    decodingMethod = "greedy_search",
                ),
            ).also { offlineRecognizer = it }

            val detector = vad ?: Vad(
                assetManager = null,
                config = VadModelConfig(
                    sileroVadModelConfig = SileroVadModelConfig(
                        model = vadFile.absolutePath,
                        threshold = 0.5f,
                        minSilenceDuration = 0.35f,
                        minSpeechDuration = 0.25f,
                        windowSize = 512,
                        maxSpeechDuration = 10.0f,
                    ),
                    sampleRate = SAMPLE_RATE,
                    numThreads = 1,
                    provider = "cpu",
                ),
            ).also { vad = it }
            return rec to detector
        }

    @SuppressLint("MissingPermission")
    fun startListening() {
        if (_uiState.value.isRecording) return
        val mode = _uiState.value.mode
        captureJob = scope.launch {
            var recorder: AudioRecord? = null
            try {
                val minBuf = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                )
                val bufSize = maxOf(minBuf, CHUNK_SAMPLES * 4)
                val audioSource = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                    MediaRecorder.AudioSource.VOICE_RECOGNITION
                } else {
                    MediaRecorder.AudioSource.MIC
                }
                recorder = AudioRecord(
                    audioSource,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufSize,
                )
                check(recorder.state == AudioRecord.STATE_INITIALIZED) {
                    "AudioRecord initialization failed"
                }

                ringBridge.reset()
                if (mode == AsrMode.TRUE_STREAMING_GIPFORMER) {
                    runTrueStreamingGipformer(recorder)
                } else {
                    runVadSegmentedVi30m(recorder)
                }
            } catch (_: CancellationException) {
                // Normal stop requested by user or lifecycle guard.
            } catch (ex: Throwable) {
                _uiState.update {
                    it.copy(statusText = "Lỗi: ${ex.message ?: ex.javaClass.simpleName}")
                }
            } finally {
                try {
                    recorder?.stop()
                } catch (_: IllegalStateException) {
                }
                recorder?.release()
                _uiState.update {
                    it.copy(isRecording = false, droppedSamples = ringBridge.droppedSamples)
                }
            }
        }
    }

    private suspend fun runTrueStreamingGipformer(recorder: AudioRecord) {
        val dir = getGipformerDir()
        require(File(dir, "encoder.int8.onnx").isFile) {
            "Chưa tải model Gipformer INT8"
        }
        val rec = ensureOnlineRecognizer(dir)
        val stream = rec.createStream()
        _uiState.update {
            it.copy(
                isRecording = true,
                statusText = "Đang nghe (Gipformer 1.5 Streaming)...",
                partialText = "",
                droppedSamples = 0L,
            )
        }
        recorder.startRecording()

        val signal = Channel<Unit>(Channel.CONFLATED)
        val producerDone = AtomicBoolean(false)
        var totalAudioS = 0.0
        var totalInferS = 0.0

        try {
            coroutineScope {
                val producer = launch(Dispatchers.IO) {
                    try {
                        try {
                            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
                        } catch (_: SecurityException) {
                        }
                        val pcm16 = ShortArray(CHUNK_SAMPLES)
                        val floatChunk = FloatArray(CHUNK_SAMPLES)
                        while (isActive) {
                            val read = recorder.read(pcm16, 0, pcm16.size)
                            if (read <= 0) continue
                            for (i in 0 until read) {
                                floatChunk[i] = pcm16[i] / 32768.0f
                            }
                            ringBridge.push(floatChunk, read)
                            signal.trySend(Unit)
                        }
                    } finally {
                        producerDone.set(true)
                        signal.close()
                    }
                }

                val consumer = launch(Dispatchers.Default) {
                    val popped = FloatArray(CHUNK_SAMPLES)
                    while (isActive) {
                        val n = ringBridge.pop(popped, CHUNK_SAMPLES)
                        if (n <= 0) {
                            if (producerDone.get()) break
                            val recv = signal.receiveCatching()
                            if (recv.isClosed) break
                            continue
                        }
                        val slice = if (n == popped.size) popped else popped.copyOf(n)
                        val t0 = System.nanoTime()
                        stream.acceptWaveform(slice, SAMPLE_RATE)
                        while (rec.isReady(stream)) {
                            rec.decode(stream)
                        }
                        val text = rec.getResult(stream).text.trim()
                        val isEndpoint = rec.isEndpoint(stream)
                        val inferMs = (System.nanoTime() - t0) / 1e6
                        totalAudioS += n.toDouble() / SAMPLE_RATE
                        totalInferS += inferMs / 1000.0
                        val rtf = totalInferS / maxOf(totalAudioS, 1e-6)
                        val drops = ringBridge.droppedSamples

                        if (isEndpoint) {
                            if (text.isNotEmpty()) {
                                _uiState.update {
                                    it.copy(
                                        finalSegments = it.finalSegments + text,
                                        partialText = "",
                                        lastChunkMs = inferMs,
                                        rtf = rtf,
                                        droppedSamples = drops,
                                    )
                                }
                            }
                            rec.reset(stream)
                        } else {
                            _uiState.update {
                                it.copy(
                                    partialText = text,
                                    lastChunkMs = inferMs,
                                    rtf = rtf,
                                    droppedSamples = drops,
                                )
                            }
                        }
                    }
                }

                producer.join()
                consumer.join()
            }
        } finally {
            // Append 1.0s tail silence so 640 ms chunk encoder flushes final words.
            try {
                val tFlush0 = System.nanoTime()
                val tail = FloatArray((SAMPLE_RATE * TAIL_PADDING_SEC).toInt())
                stream.acceptWaveform(tail, SAMPLE_RATE)
                stream.inputFinished()
                while (rec.isReady(stream)) {
                    rec.decode(stream)
                }
                val tailText = rec.getResult(stream).text.trim()
                val flushMs = (System.nanoTime() - tFlush0) / 1e6
                if (tailText.isNotEmpty()) {
                    totalInferS += flushMs / 1000.0
                    val rtf = totalInferS / maxOf(totalAudioS, 1e-6)
                    _uiState.update {
                        it.copy(
                            finalSegments = it.finalSegments + tailText,
                            partialText = "",
                            lastChunkMs = flushMs,
                            rtf = rtf,
                            droppedSamples = ringBridge.droppedSamples,
                        )
                    }
                }
            } finally {
                stream.release()
            }
        }
    }

    private suspend fun runVadSegmentedVi30m(recorder: AudioRecord) {
        val dir = getVi30mDir()
        val vadFile = getSileroVadFile()
        require(File(dir, "encoder.int8.onnx").isFile && vadFile.isFile) {
            "Chưa tải Zipformer Vi-30M hoặc Silero VAD v5"
        }
        val (rec, detector) = ensureOfflineWithVad(dir, vadFile)
        detector.reset()
        _uiState.update {
            it.copy(
                isRecording = true,
                statusText = "Đang nghe (Vi-30M + Silero VAD)...",
                partialText = "",
                droppedSamples = 0L,
            )
        }
        recorder.startRecording()

        val signal = Channel<Unit>(Channel.CONFLATED)
        val producerDone = AtomicBoolean(false)
        var totalAudioS = 0.0
        var totalInferS = 0.0

        try {
            coroutineScope {
                val producer = launch(Dispatchers.IO) {
                    try {
                        try {
                            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
                        } catch (_: SecurityException) {
                        }
                        val pcm16 = ShortArray(CHUNK_SAMPLES)
                        val floatChunk = FloatArray(CHUNK_SAMPLES)
                        while (isActive) {
                            val read = recorder.read(pcm16, 0, pcm16.size)
                            if (read <= 0) continue
                            for (i in 0 until read) {
                                floatChunk[i] = pcm16[i] / 32768.0f
                            }
                            ringBridge.push(floatChunk, read)
                            signal.trySend(Unit)
                        }
                    } finally {
                        producerDone.set(true)
                        signal.close()
                    }
                }

                val consumer = launch(Dispatchers.Default) {
                    val popped = FloatArray(CHUNK_SAMPLES)
                    while (isActive) {
                        val n = ringBridge.pop(popped, CHUNK_SAMPLES)
                        if (n <= 0) {
                            if (producerDone.get()) break
                            val recv = signal.receiveCatching()
                            if (recv.isClosed) break
                            continue
                        }
                        val slice = if (n == popped.size) popped else popped.copyOf(n)
                        val t0 = System.nanoTime()
                        detector.acceptWaveform(slice)
                        val finals = mutableListOf<String>()
                        while (!detector.empty()) {
                            val seg = detector.front()
                            val stream = rec.createStream()
                            try {
                                stream.acceptWaveform(seg.samples, SAMPLE_RATE)
                                rec.decode(stream)
                                val txt = rec.getResult(stream).text.trim()
                                if (txt.isNotEmpty()) finals.add(txt)
                            } finally {
                                stream.release()
                            }
                            detector.pop()
                        }
                        val inferMs = (System.nanoTime() - t0) / 1e6
                        totalAudioS += n.toDouble() / SAMPLE_RATE
                        totalInferS += inferMs / 1000.0
                        val rtf = totalInferS / maxOf(totalAudioS, 1e-6)
                        val drops = ringBridge.droppedSamples
                        if (finals.isNotEmpty()) {
                            _uiState.update {
                                it.copy(
                                    finalSegments = it.finalSegments + finals,
                                    lastChunkMs = inferMs,
                                    rtf = rtf,
                                    droppedSamples = drops,
                                )
                            }
                        } else {
                            _uiState.update {
                                it.copy(lastChunkMs = inferMs, rtf = rtf, droppedSamples = drops)
                            }
                        }
                    }
                }

                producer.join()
                consumer.join()
            }
        } finally {
            detector.flush()
            val flushedFinals = mutableListOf<String>()
            val tFlush0 = System.nanoTime()
            while (!detector.empty()) {
                val seg = detector.front()
                val stream = rec.createStream()
                try {
                    stream.acceptWaveform(seg.samples, SAMPLE_RATE)
                    rec.decode(stream)
                    val txt = rec.getResult(stream).text.trim()
                    if (txt.isNotEmpty()) flushedFinals.add(txt)
                } finally {
                    stream.release()
                }
                detector.pop()
            }
            val flushMs = (System.nanoTime() - tFlush0) / 1e6
            if (flushedFinals.isNotEmpty()) {
                totalInferS += flushMs / 1000.0
                val rtf = totalInferS / maxOf(totalAudioS, 1e-6)
                _uiState.update {
                    it.copy(
                        finalSegments = it.finalSegments + flushedFinals,
                        lastChunkMs = flushMs,
                        rtf = rtf,
                        droppedSamples = ringBridge.droppedSamples,
                    )
                }
            }
        }
    }

    fun stopListening() {
        captureJob?.cancel()
        captureJob = null
        _uiState.update { it.copy(isRecording = false, statusText = "Đã dừng") }
    }

    private fun releaseNativeModels() = synchronized(modelLock) {
        onlineRecognizer?.release()
        onlineRecognizer = null
        offlineRecognizer?.release()
        offlineRecognizer = null
        vad?.release()
        vad = null
        _uiState.update { it.copy(statusText = "Đã giải phóng RAM model") }
    }

    fun unloadModels() {
        val job = captureJob
        captureJob = null
        _uiState.update { it.copy(isRecording = false, statusText = "Đang giải phóng RAM model...") }
        scope.launch {
            job?.cancelAndJoin()
            releaseNativeModels()
        }
    }

    override fun close() {
        val job = captureJob
        captureJob = null
        _uiState.update { it.copy(isRecording = false) }
        if (job != null) {
            scope.launch {
                job.cancelAndJoin()
                releaseNativeModels()
                ringBridge.close()
                scope.cancel()
            }
        } else {
            releaseNativeModels()
            ringBridge.close()
            scope.cancel()
        }
    }

    companion object {
        const val SAMPLE_RATE = 16000
        const val CHUNK_SAMPLES = 1600 // 100 ms chunks fed into streaming encoder.
        const val TAIL_PADDING_SEC = 1.0
    }
}
