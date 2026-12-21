package dev.tuandung222.edgeasr

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * Atomic model downloader with SHA-256 verification and FUSE-safe move fallback.
 * Avoids SIGBUS crashes caused by mmap() reading a truncated or half-written ONNX file.
 */
object ModelDeliveryManager {
    private val sha256Regex = Regex("^[0-9a-f]{64}$")

    private const val GIPFORMER_BASE =
        "https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/resolve/main"

    val gipformerInt8Files: Map<String, String> = mapOf(
        "encoder.int8.onnx" to "$GIPFORMER_BASE/encoder.int8.onnx",
        "decoder.int8.onnx" to "$GIPFORMER_BASE/decoder.int8.onnx",
        "joiner.int8.onnx" to "$GIPFORMER_BASE/joiner.int8.onnx",
        "tokens.txt" to "$GIPFORMER_BASE/tokens.txt",
    )

    suspend fun downloadGipformerStreaming(
        targetDir: File,
        onProgress: (String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        if (!targetDir.exists()) targetDir.mkdirs()
        for ((name, url) in gipformerInt8Files) {
            val dest = File(targetDir, name)
            if (dest.isFile && dest.length() > 0L) {
                onProgress("Đã có sẵn: $name")
                continue
            }
            onProgress("Đang tải: $name ...")
            downloadFileAtomic(url, dest, expectedSha256 = null)
        }
        onProgress("Đã sẵn sàng: Gipformer 1.5 INT8 Streaming")
        targetDir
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
        try {
            val conn = (URL(fileUrl).openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 120_000
                instanceFollowRedirects = true
            }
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
