package dev.tuandung222.edgeasr

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * Atomic model downloader with pinned SHA-256 verification, cross-host redirect handling,
 * safe tar.bz2 extraction, and FUSE-safe move fallback.
 * Prevents SIGBUS crashes caused by mmap() reading a truncated or corrupted ONNX file.
 */
object ModelDeliveryManager {
    private val sha256Regex = Regex("^[0-9a-f]{64}$")

    private const val GIPFORMER_BASE =
        "https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/resolve/main"
    private const val SILERO_VAD_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"
    private const val SILERO_VAD_SHA256 =
        "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396"
    private const val VI_30M_TAR_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" +
            "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2"
    private const val VI_30M_TAR_SHA256 =
        "da8b637947091829d7ee9eda23da2a4ec7caa399233a3f4e34eb719fb2ea6b9b"
    private const val VI_30M_DIRNAME = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"

    data class PinnedFile(val url: String, val sha256: String)

    val gipformerInt8Files: Map<String, PinnedFile> = mapOf(
        "encoder.int8.onnx" to PinnedFile(
            url = "$GIPFORMER_BASE/encoder.int8.onnx",
            sha256 = "77f296c1b90146325aa00184898945d67d6482c16d58ceca8f63b9df706607e9",
        ),
        "decoder.int8.onnx" to PinnedFile(
            url = "$GIPFORMER_BASE/decoder.int8.onnx",
            sha256 = "6721f611ac4f95e4420ae274725db5fdf3cac875976fbabc46af3d646a79067e",
        ),
        "joiner.int8.onnx" to PinnedFile(
            url = "$GIPFORMER_BASE/joiner.int8.onnx",
            sha256 = "fa4d84d347d0dc772b9dd040607146e3691d3009ce105cb10341a6571bcdf75a",
        ),
        "tokens.txt" to PinnedFile(
            url = "$GIPFORMER_BASE/tokens.txt",
            sha256 = "f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15",
        ),
    )

    suspend fun downloadGipformerStreaming(
        targetDir: File,
        onProgress: (String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        if (!targetDir.exists()) targetDir.mkdirs()
        for ((name, pinned) in gipformerInt8Files) {
            val dest = File(targetDir, name)
            if (dest.isFile && dest.length() > 0L && sha256File(dest) == pinned.sha256) {
                onProgress("Đã kiểm chứng sẵn: $name")
                continue
            }
            onProgress("Đang tải & kiểm tra SHA-256: $name ...")
            downloadFileAtomic(pinned.url, dest, expectedSha256 = pinned.sha256)
        }
        onProgress("Đã sẵn sàng (SHA-256 OK): Gipformer 1.5 INT8 Streaming")
        targetDir
    }

    suspend fun downloadVi30mAndSileroVad(
        modelsRoot: File,
        onProgress: (String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        if (!modelsRoot.exists()) modelsRoot.mkdirs()
        val vadFile = File(modelsRoot, "silero_vad_v5.onnx")
        if (!(vadFile.isFile && vadFile.length() > 0L && sha256File(vadFile) == SILERO_VAD_SHA256)) {
            onProgress("Đang tải & kiểm tra SHA-256: silero_vad_v5.onnx ...")
            downloadFileAtomic(SILERO_VAD_URL, vadFile, expectedSha256 = SILERO_VAD_SHA256)
        } else {
            onProgress("Đã kiểm chứng sẵn: silero_vad_v5.onnx")
        }

        val vi30mDir = File(modelsRoot, VI_30M_DIRNAME)
        if (!File(vi30mDir, "encoder.int8.onnx").isFile) {
            val tmpArchive = File(modelsRoot, ".$VI_30M_DIRNAME.tar.bz2")
            try {
                onProgress("Đang tải & kiểm tra SHA-256: Vi-30M INT8 (~26 MB nén)...")
                downloadFileAtomic(VI_30M_TAR_URL, tmpArchive, expectedSha256 = VI_30M_TAR_SHA256)
                onProgress("Đang giải nén an toàn Vi-30M INT8...")
                safeExtractTarBz2(tmpArchive, modelsRoot)
            } finally {
                tmpArchive.delete()
            }
        } else {
            onProgress("Đã có sẵn: $VI_30M_DIRNAME")
        }
        onProgress("Đã sẵn sàng (SHA-256 OK): Zipformer Vi-30M + Silero VAD v5")
        vi30mDir
    }

    private fun openWithRedirects(initialUrl: String, maxRedirects: Int = 5): HttpURLConnection {
        var currentUrl = URL(initialUrl)
        repeat(maxRedirects + 1) {
            val conn = (currentUrl.openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 180_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "EdgeStreamingAsr-Android/0.1")
            }
            val code = conn.responseCode
            if (code in setOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                    ?: error("HTTP $code redirect missing Location header for $currentUrl")
                conn.disconnect()
                currentUrl = URL(currentUrl, loc)
                return@repeat
            }
            if (code !in 200..299) {
                conn.disconnect()
                error("HTTP $code downloading $currentUrl")
            }
            return conn
        }
        error("Too many HTTP redirects (> $maxRedirects) for $initialUrl")
    }

    fun downloadFileAtomic(
        fileUrl: String,
        targetFile: File,
        expectedSha256: String?,
    ): String {
        val parent = targetFile.parentFile ?: error("Missing parent dir for $targetFile")
        if (!parent.exists()) parent.mkdirs()
        val tmpPath = Files.createTempFile(parent.toPath(), ".${targetFile.name}.", ".part")
        val tmpFile = tmpPath.toFile()
        var conn: HttpURLConnection? = null
        try {
            conn = openWithRedirects(fileUrl)
            conn.inputStream.use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        output.write(buf, 0, n)
                    }
                    output.flush()
                    output.fd.sync()
                }
            }
            val digest = sha256File(tmpFile)
            if (expectedSha256 != null) {
                val clean = expectedSha256.lowercase()
                require(sha256Regex.matches(clean)) { "Invalid SHA-256 format" }
                if (digest != clean) {
                    throw SecurityException("SHA-256 mismatch for ${targetFile.name}")
                }
            }
            try {
                Files.move(
                    tmpPath,
                    targetFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmpPath, targetFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            return digest
        } catch (ex: Exception) {
            tmpFile.delete()
            throw ex
        } finally {
            conn?.disconnect()
        }
    }

    private fun safeExtractTarBz2(archiveFile: File, targetDir: File) {
        val canonicalRoot = targetDir.canonicalPath + File.separator
        BufferedInputStream(FileInputStream(archiveFile)).use { buffered ->
            BZip2CompressorInputStream(buffered).use { bzip ->
                TarArchiveInputStream(bzip).use { tar ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val entry = tar.nextEntry ?: break
                        val outFile = File(targetDir, entry.name)
                        val canonicalOut = outFile.canonicalPath
                        if (!canonicalOut.startsWith(canonicalRoot) &&
                            canonicalOut != targetDir.canonicalPath
                        ) {
                            throw SecurityException("Unsafe tar entry rejected: ${entry.name}")
                        }
                        if (entry.isDirectory) {
                            if (!outFile.exists()) outFile.mkdirs()
                        } else if (entry.isFile) {
                            outFile.parentFile?.let { if (!it.exists()) it.mkdirs() }
                            FileOutputStream(outFile).use { out ->
                                while (true) {
                                    val n = tar.read(buf)
                                    if (n < 0) break
                                    out.write(buf, 0, n)
                                }
                                out.flush()
                                out.fd.sync()
                            }
                        }
                    }
                }
            }
        }
    }

    fun sha256File(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
