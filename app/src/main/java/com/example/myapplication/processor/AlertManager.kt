package com.example.myapplication.processor

import android.content.Context
import com.example.myapplication.R
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.IntersectionType
import com.example.myapplication.model.PathSafety
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.RoadState
import com.example.myapplication.voice.TtsManager
import java.util.concurrent.ConcurrentHashMap

enum class RoadAlertType {
    PATH_UNSAFE,
    OBSTACLE_IN_PATH,
    VEHICLE_APPROACHING,
    PEDESTRIAN_CROSSING,
    T_JUNCTION,
    CURVE,
    NONE
}

class AlertManager(private val context: Context) {

    private val lastAlertTimes = ConcurrentHashMap<RoadAlertType, Long>()
    private val cooldownMs = 5000L

    fun getAlerts(
        roadResult: RoadIntelligenceResult,
        pathSafety: PathSafety,
        objects: List<DetectedObject>
    ): List<Pair<String, TtsManager.Priority>> {
        val currentTime = System.currentTimeMillis()
        val activeAlerts = mutableListOf<RoadAlertType>()

        // 1. PATH_UNSAFE
        if (pathSafety == PathSafety.UNSAFE) {
            activeAlerts.add(RoadAlertType.PATH_UNSAFE)
        }

        // 2. OBSTACLE_IN_PATH
        if (objects.any { it.pathRisk.contains("high", ignoreCase = true) && it.position.contains("center", ignoreCase = true) }) {
            activeAlerts.add(RoadAlertType.OBSTACLE_IN_PATH)
        }

        // 3. VEHICLE_APPROACHING
        if (objects.any { it.`object`.lowercase().contains("car") && it.movement?.lowercase()?.contains("approaching") == true }) {
            activeAlerts.add(RoadAlertType.VEHICLE_APPROACHING)
        }

        // 4. PEDESTRIAN_CROSSING
        if (objects.any { it.`object`.lowercase().contains("person") && it.position.lowercase().contains("center") }) {
            activeAlerts.add(RoadAlertType.PEDESTRIAN_CROSSING)
        }

        // 5. T_JUNCTION
        if (roadResult.intersectionType == IntersectionType.T_JUNCTION) {
            activeAlerts.add(RoadAlertType.T_JUNCTION)
        }

        // 6. CURVE
        if (roadResult.roadState == RoadState.CURVE_LEFT || roadResult.roadState == RoadState.CURVE_RIGHT) {
            activeAlerts.add(RoadAlertType.CURVE)
        }

        // Filter by priority and cooldown
        return activeAlerts
            .sortedBy { getPriorityValue(it) }
            .filter { alertType ->
                val lastTime = lastAlertTimes[alertType] ?: 0L
                if (currentTime - lastTime >= cooldownMs) {
                    lastAlertTimes[alertType] = currentTime
                    true
                } else {
                    false
                }
            }
            .map { alertType ->
                generateAlertMessage(alertType, roadResult) to mapToTtsPriority(alertType)
            }
    }

    private fun getPriorityValue(type: RoadAlertType): Int {
        return when (type) {
            RoadAlertType.PATH_UNSAFE -> 0
            RoadAlertType.OBSTACLE_IN_PATH -> 1
            RoadAlertType.VEHICLE_APPROACHING -> 2
            RoadAlertType.PEDESTRIAN_CROSSING -> 3
            RoadAlertType.T_JUNCTION -> 4
            RoadAlertType.CURVE -> 5
            RoadAlertType.NONE -> 6
        }
    }

    private fun mapToTtsPriority(type: RoadAlertType): TtsManager.Priority {
        return when (type) {
            RoadAlertType.PATH_UNSAFE, RoadAlertType.OBSTACLE_IN_PATH -> TtsManager.Priority.CRITICAL
            RoadAlertType.VEHICLE_APPROACHING, RoadAlertType.PEDESTRIAN_CROSSING -> TtsManager.Priority.HIGH
            else -> TtsManager.Priority.MEDIUM
        }
    }

    private fun generateAlertMessage(type: RoadAlertType, roadResult: RoadIntelligenceResult): String {
        return when (type) {
            RoadAlertType.PATH_UNSAFE -> context.getString(R.string.safety_unsafe)
            RoadAlertType.OBSTACLE_IN_PATH -> context.getString(R.string.hazard_object)
            RoadAlertType.VEHICLE_APPROACHING -> context.getString(R.string.hazard_collision)
            RoadAlertType.PEDESTRIAN_CROSSING -> context.getString(R.string.hazard_pedestrian)
            RoadAlertType.T_JUNCTION -> context.getString(R.string.intersection_t_junction)
            RoadAlertType.CURVE -> {
                if (roadResult.roadState == RoadState.CURVE_LEFT) 
                    context.getString(R.string.road_curve_left) 
                else 
                    context.getString(R.string.road_curve_right)
            }
            RoadAlertType.NONE -> ""
        }
    }
}
