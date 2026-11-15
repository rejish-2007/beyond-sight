package com.example.myapplication.processor

import android.content.Context
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.voice.TtsManager
import java.util.concurrent.ConcurrentHashMap

class EventDeduplicator(private val context: Context, private val cooldownMs: Long = 4000L) {

    data class EventState(
        val trackingId: Int?,
        val objectType: String,
        val position: String,
        val movement: String?,
        val risk: String,
        val moving: Boolean,
        val lastSpokenTime: Long
    )

    private val eventStates = ConcurrentHashMap<String, EventState>()

    fun processObjects(objects: List<DetectedObject>): List<Pair<String, TtsManager.Priority>> {
        val currentTime = System.currentTimeMillis()
        val alerts = mutableListOf<Pair<String, TtsManager.Priority>>()

        objects.forEach { obj ->
            val key = obj.trackingId?.toString() ?: obj.`object`
            val prevState = eventStates[key]

            if (shouldAlert(obj, prevState, currentTime)) {
                val speechText = generateSpeechString(obj)
                val priority = mapRiskToPriority(obj)
                alerts.add(speechText to priority)

                eventStates[key] = EventState(
                    trackingId = obj.trackingId,
                    objectType = obj.`object`,
                    position = obj.position,
                    movement = obj.movement,
                    risk = obj.pathRisk,
                    moving = obj.moving,
                    lastSpokenTime = currentTime
                )
            }
        }
        
        return alerts
    }

    private fun shouldAlert(obj: DetectedObject, prevState: EventState?, currentTime: Long): Boolean {
        // Condition 1: New object
        if (prevState == null) return true

        // Condition 2: Cooldown expired (4s)
        val timeDiff = currentTime - prevState.lastSpokenTime
        if (timeDiff >= cooldownMs) return true

        // Condition 3: Risk increased
        if (obj.pathRisk != prevState.risk && isRiskHigher(obj.pathRisk, prevState.risk)) return true

        // Condition 4: Direction/Position changed
        if (obj.position != prevState.position) return true

        // Condition 5: Movement state changed
        if (obj.moving != prevState.moving) return true

        // Condition 6: Movement direction changed
        if (obj.movement != prevState.movement && obj.movement != null) return true

        // Condition 7: Object re-classification (same ID, different object type)
        if (obj.`object` != prevState.objectType) return true

        // Condition 8: Critical risk immediate update (if risk is critical and at least 1s passed)
        if (obj.pathRisk.lowercase() == "critical" && timeDiff > 1000L && obj.pathRisk != prevState.risk) return true

        return false
    }

    private fun isRiskHigher(newRisk: String, oldRisk: String): Boolean {
        val riskMap = mapOf("low" to 0, "medium" to 1, "high" to 2, "critical" to 3)
        return (riskMap[newRisk.lowercase()] ?: 0) > (riskMap[oldRisk.lowercase()] ?: 0)
    }

    private fun mapRiskToPriority(obj: DetectedObject): TtsManager.Priority {
        val risk = obj.pathRisk.lowercase()
        val position = obj.position.uppercase()
        
        return when {
            risk == "critical" -> TtsManager.Priority.CRITICAL
            risk == "high" -> TtsManager.Priority.HIGH
            position == "CENTER" -> TtsManager.Priority.MEDIUM // Object ahead but not high risk
            risk == "medium" -> TtsManager.Priority.MEDIUM
            else -> TtsManager.Priority.LOW
        }
    }

    private fun generateSpeechString(obj: DetectedObject): String {
        val riskLower = obj.pathRisk.lowercase()
        // BUG-006 FIX: Use displayLabel (preserves Gemini-sourced specific names via ObjectTracker)
        // instead of obj.`object` (raw ML Kit coarse category). Falls back to `object` if label is null/blank.
        val displayName = obj.displayLabel
        val objLower = displayName.lowercase()
        val position = obj.position.uppercase()

        // Use localized hazard states if risk is high/critical
        if (riskLower == "critical" || riskLower == "high") {
            if (objLower.contains("person") || objLower.contains("pedestrian")) {
                return context.getString(com.example.myapplication.R.string.hazard_pedestrian)
            }
            if (objLower.contains("car") || objLower.contains("vehicle") || objLower.contains("truck")) {
                return context.getString(com.example.myapplication.R.string.hazard_collision)
            }
            return context.getString(com.example.myapplication.R.string.hazard_object)
        }

        if (position == "CENTER") {
            return "$displayName ahead."
        }

        val movementPart = if (obj.moving && obj.movement != null) " ${obj.movement}" else ""
        // For lower risk, we use what Gemini provided
        return "$displayName at ${obj.position}$movementPart."
    }

    // Reuse Priority from TtsManager or define here. 
    // Since TtsManager defines it, I'll use a local copy or just use the TtsManager one if I want to be tight.
    // I'll define a local one to keep Deduplicator decoupled if possible, but the prompt says map to TtsManager priorities.
}

// I'll move the Priority enum to a shared place or just use TtsManager.Priority
// Let's use TtsManager.Priority by importing it.
