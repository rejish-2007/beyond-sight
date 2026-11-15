package com.example.myapplication.logger

import android.content.Context
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class DiagnosticLogEntry(
    val timestamp: String,
    val mode: String,
    val frameQuality: String,
    val aiResult: String,
    val finalState: String,
    val sensorValue: String
)

class OptInDiagnosticLogger(private val context: Context) {
    private val _isLoggingEnabled = MutableStateFlow(false)
    val isLoggingEnabled = _isLoggingEnabled.asStateFlow()

    private val _recentLogs = MutableStateFlow<List<DiagnosticLogEntry>>(emptyList())
    val recentLogs = _recentLogs.asStateFlow()

    private val dateFormat = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US)
    private val targetFile: File by lazy {
        File(context.filesDir, "beyond_sight_diagnostic_log.csv")
    }

    fun setLoggingEnabled(enabled: Boolean) {
        _isLoggingEnabled.value = enabled
        Log.d("OptInDiagnosticLogger", "Diagnostic logging set to: $enabled")
    }

    @Synchronized
    fun logEvent(
        mode: String,
        frameQuality: String,
        aiResult: String,
        finalState: String,
        sensorValue: String
    ) {
        if (!_isLoggingEnabled.value) return

        val now = dateFormat.format(Date())
        val entry = DiagnosticLogEntry(
            timestamp = now,
            mode = mode,
            frameQuality = frameQuality,
            aiResult = aiResult.replace(",", ";"),
            finalState = finalState,
            sensorValue = sensorValue
        )

        val updated = (_recentLogs.value + entry).takeLast(100)
        _recentLogs.value = updated

        try {
            if (!targetFile.exists()) {
                targetFile.writeText("Timestamp,Mode,FrameQuality,AiResult,FinalState,SensorValue\n")
            }
            targetFile.appendText("$now,$mode,$frameQuality,${entry.aiResult},$finalState,$sensorValue\n")
        } catch (e: Exception) {
            Log.e("OptInDiagnosticLogger", "Failed to write log entry", e)
        }
    }

    fun getLogFile(): File = targetFile
}
