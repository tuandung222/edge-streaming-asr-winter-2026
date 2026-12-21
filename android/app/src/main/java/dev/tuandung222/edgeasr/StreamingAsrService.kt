package dev.tuandung222.edgeasr

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Binder
import android.os.Build
import android.os.IBinder
import java.io.File

/**
 * Reusable Android Foreground/Bound Service hosting a single shared StreamingAsrController.
 *
 * Allows Activities, background recording sessions, or companion UI components to bind
 * via LocalBinder without reloading ~69 MiB of model weights across screen transitions.
 * Compliant with Android 14+ (API 34+) foregroundServiceType="microphone".
 */
class StreamingAsrService : Service() {
    private val binder = LocalBinder()
    lateinit var controller: StreamingAsrController
        private set

    inner class LocalBinder : Binder() {
        fun getService(): StreamingAsrService = this@StreamingAsrService
        fun getController(): StreamingAsrController = controller
    }

    override fun onCreate() {
        super.onCreate()
        val modelsRoot = getExternalFilesDir("models") ?: File(filesDir, "models")
        controller = StreamingAsrController(modelsRoot)
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val notification = buildForegroundNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        controller.close()
        super.onDestroy()
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val mgr = getSystemService(NotificationManager::class.java)
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Edge Streaming ASR",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Nhận dạng giọng nói streaming trên thiết bị"
            }
            mgr.createNotificationChannel(channel)
        }
    }

    private fun buildForegroundNotification(): Notification {
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        return builder
            .setContentTitle("Edge Streaming ASR")
            .setContentText("Dịch vụ nhận dạng giọng nói đang hoạt động")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .build()
    }

    companion object {
        const val CHANNEL_ID = "edge_streaming_asr_channel"
        const val NOTIFICATION_ID = 1001
    }
}
