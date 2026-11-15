package com.example.myapplication.sensor

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class SensorHardwareStatus {
    SENSOR_NOT_CONFIGURED,
    SENSOR_UNAVAILABLE,
    SENSOR_CONNECTED,
    HAZARD_DETECTED,
    UNKNOWN,
    PERCEPTION_FAILURE
}

data class SensorReading(
    val connectionState: ConnectionState = ConnectionState.DISCONNECTED,
    val distanceCm: Float = -1f,
    val timestampMs: Long = 0L,
    val isValid: Boolean = false
) {
    enum class ConnectionState {
        DISCONNECTED,
        CONNECTING,
        CONNECTED,
        ERROR
    }

    val isStale: Boolean
        get() = (System.currentTimeMillis() - timestampMs) > 2000L
}

class SensorRepository {
    private val _sensorState = MutableStateFlow(SensorReading())
    val sensorState: StateFlow<SensorReading> = _sensorState.asStateFlow()

    private var isSensorExpected: Boolean = false

    fun setSensorExpected(expected: Boolean) {
        isSensorExpected = expected
    }

    fun isSensorExpected(): Boolean = isSensorExpected

    fun getHardwareStatus(): SensorHardwareStatus {
        if (!isSensorExpected) return SensorHardwareStatus.SENSOR_NOT_CONFIGURED
        val reading = _sensorState.value
        return when {
            reading.connectionState == SensorReading.ConnectionState.CONNECTED && !reading.isStale && reading.isValid -> {
                if (reading.distanceCm in 0f..100f) SensorHardwareStatus.HAZARD_DETECTED
                else SensorHardwareStatus.SENSOR_CONNECTED
            }
            reading.connectionState == SensorReading.ConnectionState.DISCONNECTED || reading.connectionState == SensorReading.ConnectionState.ERROR || reading.isStale -> {
                SensorHardwareStatus.SENSOR_UNAVAILABLE
            }
            else -> SensorHardwareStatus.UNKNOWN
        }
    }

    @Synchronized
    fun updateReading(distanceCm: Float, connectionState: SensorReading.ConnectionState = SensorReading.ConnectionState.CONNECTED) {
        val now = System.currentTimeMillis()
        val valid = distanceCm in 0f..800f
        _sensorState.value = SensorReading(
            connectionState = connectionState,
            distanceCm = distanceCm,
            timestampMs = now,
            isValid = valid
        )
    }

    @Synchronized
    fun disconnect() {
        _sensorState.value = SensorReading(
            connectionState = SensorReading.ConnectionState.DISCONNECTED,
            distanceCm = -1f,
            timestampMs = System.currentTimeMillis(),
            isValid = false
        )
    }
}
