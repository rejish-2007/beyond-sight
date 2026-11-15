package com.example.myapplication.processor

import android.util.Log
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.PathSafety
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.RoadState
import com.example.myapplication.model.VisionAnalysisResult
import com.example.myapplication.sensor.SensorReading
import com.example.myapplication.sensor.SensorRepository
import com.example.myapplication.sensor.SensorHardwareStatus

class PathSafetyAnalyzer(
    private val sensorRepository: SensorRepository? = null
) {
    private var lastRawSafety: PathSafety = PathSafety.UNKNOWN
    private var consecutiveSafeCount: Int = 0

    companion object {
        private const val TAG = "PathSafetyAnalyzer"
        private val HAZARD_KEYWORDS = listOf(
            "glass door", "glass wall", "transparent", "stairs down", "staircase down",
            "drop", "ledge", "cliff", "hole", "wet floor", "spill", "slippery",
            "moving car", "moving vehicle", "dark", "low light", "pitch black", "blurry"
        )
    }

    fun analyze(
        localRoadResult: RoadIntelligenceResult,
        geminiResult: VisionAnalysisResult?,
        lastAiSuccessTimestamp: Long = 0L,
        frameAgeMs: Long = 0L
    ): PathSafety {
        // STEP 4 CRITICAL: Freshness & Evidence Guard
        val now = System.currentTimeMillis()
        val isAiResultFresh = (lastAiSuccessTimestamp > 0 && (now - lastAiSuccessTimestamp) <= 3000L)
        val isFrameFresh = frameAgeMs <= 500L

        if (!isFrameFresh) {
            Log.w(TAG, "STALE_FRAME age=${frameAgeMs}ms: SAFE strictly forbidden -> UNKNOWN")
            consecutiveSafeCount = 0
            return PathSafety.UNKNOWN
        }

        val rawSafety = computeRawSafety(localRoadResult, geminiResult, isAiResultFresh)

        // Sensor Fusion Enforcement with Explicit Hardware Status Distinction
        val sensorStatus = sensorRepository?.getHardwareStatus() ?: SensorHardwareStatus.SENSOR_NOT_CONFIGURED
        when (sensorStatus) {
            SensorHardwareStatus.SENSOR_NOT_CONFIGURED -> {
                // If no sensor hardware is expected, do not wait indefinitely; continue with validated vision
                Log.d(TAG, "SENSOR_NOT_CONFIGURED: Relying on validated vision perception")
            }
            SensorHardwareStatus.SENSOR_UNAVAILABLE,
            SensorHardwareStatus.PERCEPTION_FAILURE,
            SensorHardwareStatus.UNKNOWN -> {
                // If sensor is expected but unavailable/disconnected: preserve uncertainty, do NOT treat as SAFE
                Log.w(TAG, "SENSOR_UNAVAILABLE or UNCERTAIN: Forcing UNKNOWN state")
                consecutiveSafeCount = 0
                return PathSafety.UNKNOWN
            }
            SensorHardwareStatus.HAZARD_DETECTED -> {
                Log.w(TAG, "SENSOR_HAZARD_DETECTED: Escalating to UNSAFE")
                consecutiveSafeCount = 0
                return PathSafety.UNSAFE
            }
            SensorHardwareStatus.SENSOR_CONNECTED -> {
                val sensorReading = sensorRepository?.sensorState?.value
                if (sensorReading != null && sensorReading.distanceCm in 100f..200f && rawSafety == PathSafety.SAFE) {
                    Log.w(TAG, "SENSOR_MEDIUM_OBSTACLE distance=${sensorReading.distanceCm}cm: Escalating to CAUTION")
                    consecutiveSafeCount = 0
                    return PathSafety.CAUTION
                }
            }
        }

        // Post-Parse Hazard Guard
        val textCorpus = (geminiResult?.scene ?: "") + " " + geminiResult?.objects?.joinToString(" ") { it.displayLabel }
        val lowerCorpus = textCorpus.lowercase()

        for (keyword in HAZARD_KEYWORDS) {
            if (lowerCorpus.contains(keyword)) {
                Log.w(TAG, "HAZARD_GUARD_TRIPPED keyword='$keyword': SAFE strictly forbidden")
                consecutiveSafeCount = 0
                return if (keyword.contains("stairs down") || keyword.contains("drop") || keyword.contains("moving")) {
                    PathSafety.UNSAFE
                } else {
                    PathSafety.CAUTION
                }
            }
        }

        // 2-Consecutive Cycle Guard for SAFE
        if (rawSafety == PathSafety.SAFE) {
            consecutiveSafeCount++
            if (consecutiveSafeCount >= 2 && localRoadResult.confidence >= 0.9f) {
                lastRawSafety = PathSafety.SAFE
                return PathSafety.SAFE
            } else {
                Log.d(TAG, "SAFE candidate frame 1/2: Holding CAUTION until 2nd consecutive match")
                return PathSafety.CAUTION
            }
        } else {
            consecutiveSafeCount = 0
            lastRawSafety = rawSafety
            return rawSafety
        }
    }

    private fun computeRawSafety(
        localRoadResult: RoadIntelligenceResult,
        geminiResult: VisionAnalysisResult?,
        isAiResultFresh: Boolean
    ): PathSafety {
        val roadSafety = when (localRoadResult.roadState) {
            RoadState.UNKNOWN -> PathSafety.CAUTION
            else -> localRoadResult.pathSafety
        }

        if (geminiResult == null || !isAiResultFresh) {
            return if (roadSafety == PathSafety.SAFE && localRoadResult.confidence >= 0.95f) PathSafety.SAFE else PathSafety.UNKNOWN
        }

        val geminiSafety = geminiResult.roadIntelligence?.pathSafety ?: PathSafety.UNKNOWN
        val objectsSafety = checkObjectsSafety(geminiResult.objects)

        return when {
            geminiSafety == PathSafety.UNSAFE || objectsSafety == PathSafety.UNSAFE || roadSafety == PathSafety.UNSAFE -> PathSafety.UNSAFE
            geminiSafety == PathSafety.CAUTION || objectsSafety == PathSafety.CAUTION || roadSafety == PathSafety.CAUTION -> PathSafety.CAUTION
            (geminiSafety == PathSafety.SAFE || geminiSafety == PathSafety.UNKNOWN) && objectsSafety == PathSafety.SAFE && roadSafety == PathSafety.SAFE -> PathSafety.SAFE
            else -> PathSafety.UNKNOWN
        }
    }

    private fun checkObjectsSafety(objects: List<DetectedObject>): PathSafety {
        var safety = PathSafety.SAFE

        for (obj in objects) {
            val isCenter = obj.position.contains("center", ignoreCase = true) ||
                           obj.position.contains("middle", ignoreCase = true)

            val isApproaching = obj.movement?.contains("approaching", ignoreCase = true) == true ||
                               obj.pathRisk.contains("high", ignoreCase = true)

            if (isCenter && isApproaching) {
                return PathSafety.UNSAFE
            }

            if (isCenter || isApproaching) {
                safety = PathSafety.CAUTION
            }
        }

        return safety
    }
}
