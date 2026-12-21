package dev.tuandung222.edgeasr

import android.app.Application
import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.os.Build
import android.os.PowerManager
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Android 14/15+ compliant memory & thermal guard.
 *
 * - Never unloads the ASR model on TRIM_MEMORY_UI_HIDDEN (20).
 * - Uses TRIM_MEMORY_BACKGROUND (40) on Android 14+ (API 34+).
 * - Checks initial thermal status immediately upon registration.
 */
class ThermalMemoryGuard(
    private val application: Application,
    private val onThermalStatusChanged: (Int) -> Unit,
    private val onUnloadRequested: () -> Unit,
) : ComponentCallbacks2 {
    private val powerManager = application.getSystemService(PowerManager::class.java)
    private val registered = AtomicBoolean(false)

    private val thermalListener = PowerManager.OnThermalStatusChangedListener { status ->
        onThermalStatusChanged(status)
        if (status >= PowerManager.THERMAL_STATUS_CRITICAL) {
            onUnloadRequested()
        }
    }

    fun register() {
        if (!registered.compareAndSet(false, true)) return
        application.registerComponentCallbacks(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val initialStatus = powerManager.currentThermalStatus
            onThermalStatusChanged(initialStatus)
            powerManager.addThermalStatusListener(thermalListener)
            if (initialStatus >= PowerManager.THERMAL_STATUS_CRITICAL) {
                onUnloadRequested()
            }
        }
    }

    fun unregister() {
        if (!registered.compareAndSet(true, false)) return
        application.unregisterComponentCallbacks(this)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            powerManager.removeThermalStatusListener(thermalListener)
        }
    }

    override fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) {
            onUnloadRequested()
            return
        }
        // TRIM_MEMORY_RUNNING_CRITICAL (15) stopped being dispatched on Android 14+ (API 34+).
        @Suppress("DEPRECATION")
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
        ) {
            onUnloadRequested()
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) = Unit

    @Deprecated("Deprecated in Android API 34")
    override fun onLowMemory() {
        onUnloadRequested()
    }
}
