package dev.tuandung222.edgeasr

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var controller: StreamingAsrController
    private lateinit var guard: ThermalMemoryGuard

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val modelsRoot = getExternalFilesDir("models") ?: File(filesDir, "models")
        controller = StreamingAsrController(modelsRoot)
        guard = ThermalMemoryGuard(
            application = application,
            onThermalStatusChanged = { controller.updateThermalStatus(it) },
            onUnloadRequested = { controller.unloadModels() },
        )
        guard.register()

        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    StreamingAsrScreen(controller = controller)
                }
            }
        }
    }

    override fun onDestroy() {
        guard.unregister()
        controller.close()
        super.onDestroy()
    }
}

@Composable
private fun StreamingAsrScreen(controller: StreamingAsrController) {
    val state by controller.uiState.collectAsState()
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            controller.startListening()
        } else {
            controller.updateStatus("Cần cấp quyền Microphone để ghi âm")
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = "Edge Streaming ASR",
            style = MaterialTheme.typography.headlineSmall,
            fontWeight = FontWeight.Bold,
        )
        Text(
            text = state.statusText,
            style = MaterialTheme.typography.bodyMedium,
        )

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            AsrMode.entries.forEach { mode ->
                FilterChip(
                    selected = state.mode == mode,
                    onClick = { controller.setMode(mode) },
                    label = { Text(if (mode == AsrMode.TRUE_STREAMING_GIPFORMER) "Gipformer 68M" else "Vi-30M+VAD") },
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Button(
                onClick = {
                    if (state.isRecording) {
                        controller.stopListening()
                    } else {
                        val granted = ContextCompat.checkSelfPermission(
                            context,
                            Manifest.permission.RECORD_AUDIO,
                        ) == PackageManager.PERMISSION_GRANTED
                        if (granted) {
                            controller.startListening()
                        } else {
                            permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                        }
                    }
                },
            ) {
                Text(if (state.isRecording) "Dừng" else "Bắt đầu nghe")
            }

            OutlinedButton(
                enabled = !state.isRecording,
                onClick = {
                    scope.launch {
                        try {
                            if (state.mode == AsrMode.TRUE_STREAMING_GIPFORMER) {
                                ModelDeliveryManager.downloadGipformerStreaming(
                                    targetDir = controller.getGipformerDir(),
                                    onProgress = { controller.updateStatus(it) },
                                )
                            } else {
                                ModelDeliveryManager.downloadVi30mAndSileroVad(
                                    modelsRoot = controller.getModelsRoot(),
                                    onProgress = { controller.updateStatus(it) },
                                )
                            }
                        } catch (ex: Exception) {
                            controller.updateStatus("Tải model lỗi: ${ex.message}")
                        }
                    }
                },
            ) {
                Text(
                    if (state.mode == AsrMode.TRUE_STREAMING_GIPFORMER) {
                        "Tải Gipformer INT8"
                    } else {
                        "Tải Vi-30M + VAD"
                    },
                )
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(
                    text = "HUD Hiệu năng (Runtime)",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold,
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "RTF: %.3f  |  Chunk: %.1f ms  |  Drops: %d  |  Thermal: %d  |  Page: %d B"
                        .format(
                            state.rtf,
                            state.lastChunkMs,
                            state.droppedSamples,
                            state.thermalStatus,
                            state.pageSizeBytes,
                        ),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        Card(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(12.dp)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    text = "Bản ghi trực tiếp (Tiếng Việt)",
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = FontWeight.SemiBold,
                )
                state.finalSegments.forEach { line ->
                    Text(text = "• $line", style = MaterialTheme.typography.bodyLarge)
                }
                if (state.partialText.isNotEmpty()) {
                    Text(
                        text = "... ${state.partialText}",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
            }
        }
    }
}
