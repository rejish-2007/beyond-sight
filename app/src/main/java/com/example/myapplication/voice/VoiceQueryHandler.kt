package com.example.myapplication.voice

import android.util.Log
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.processor.FusedActionRecommendation
import com.example.myapplication.processor.FusedHazardAssessment
import com.example.myapplication.model.PathAnalysisResult
import com.example.myapplication.model.VerticalTransition
import com.example.myapplication.processor.PrimaryHazardCategory

/**
 * QueryIntent classifies user voice questions into structured semantic intents.
 */
enum class QueryIntent {
    OBJECT_AHEAD,       // "What is ahead?" / "What do you see?"
    OBSTACLE_CHECK,     // "Is there an obstacle?" / "Is anything blocking me?"
    SPATIAL_LEFT,       // "What is on my left?"
    SPATIAL_RIGHT,      // "What is on my right?"
    PATH_STATUS,        // "Is the path blocked?" / "Can I walk forward?"
    HAZARD_CHECK,       // "Are there any stairs or hazards?"
    SCENE_SUMMARY,      // "Describe the room" / "What is around me?"
    UNKNOWN             // Unsupported enquiry
}

/**
 * LiveSceneContext represents the real-time perceptual snapshot available for question answering.
 */
data class LiveSceneContext(
    val timestampMs: Long,
    val detectedObjects: List<DetectedObject> = emptyList(),
    val pathAnalysis: PathAnalysisResult? = null,
    val hazardAssessment: FusedHazardAssessment? = null,
    val isCameraActive: Boolean = true
)

/**
 * VoiceQueryHandler delivers instant, fact-based, privacy-first on-device answers
 * to visually impaired users from current scene evidence without cloud hallucination.
 */
class VoiceQueryHandler(
    private val maxStaleAgeMs: Long = 3500L
) {
    companion object {
        private const val TAG = "VoiceQueryHandler"
    }

    /**
     * Classifies a natural language voice query into a structured QueryIntent.
     */
    fun classifyIntent(query: String): QueryIntent {
        val q = query.lowercase().trim()
        return when {
            q.contains("left") -> QueryIntent.SPATIAL_LEFT
            q.contains("right") -> QueryIntent.SPATIAL_RIGHT
            q.contains("stair") || q.contains("hazard") || q.contains("step") || q.contains("drop") -> QueryIntent.HAZARD_CHECK
            q.contains("obstacle") || q.contains("blocking") || q.contains("anything in the way") -> QueryIntent.OBSTACLE_CHECK
            q.contains("path blocked") || q.contains("can i walk") || q.contains("is it clear") || q.contains("path") -> QueryIntent.PATH_STATUS
            q.contains("ahead") || q.contains("front") || q.contains("see ahead") -> QueryIntent.OBJECT_AHEAD
            q.contains("describe") || q.contains("around me") || q.contains("room") || q.contains("summary") -> QueryIntent.SCENE_SUMMARY
            q.contains("what do you see") || q.contains("what is this") -> QueryIntent.OBJECT_AHEAD
            else -> QueryIntent.UNKNOWN
        }
    }

    /**
     * Answers a voice question using verified, fresh scene evidence.
     */
    fun answerQuery(
        query: String,
        context: LiveSceneContext,
        now: Long = System.currentTimeMillis()
    ): String {
        // STEP 1: Camera Activity Guard
        if (!context.isCameraActive) {
            return "Camera is currently unavailable. Please ensure camera permissions and pipeline are active."
        }

        // STEP 2: Freshness Control (Reject stale scene info > 3500ms)
        val ageMs = now - context.timestampMs
        if (ageMs > maxStaleAgeMs || context.timestampMs == 0L) {
            return "The current camera scene is unavailable or outdated. Please point the camera forward."
        }

        val intent = classifyIntent(query)
        val objects = context.detectedObjects
        val centerObjects = objects.filter { it.position.contains("center", ignoreCase = true) }
        val leftObjects = objects.filter { it.position.contains("left", ignoreCase = true) }
        val rightObjects = objects.filter { it.position.contains("right", ignoreCase = true) }

        return when (intent) {
            QueryIntent.OBJECT_AHEAD -> {
                if (centerObjects.isNotEmpty()) {
                    val names = centerObjects.map { it.displayLabel }.distinct().joinToString(", ")
                    "Ahead of you: $names."
                } else if (objects.isNotEmpty()) {
                    val allNames = objects.map { "${it.displayLabel} on ${it.position.lowercase()}" }.joinToString(", ")
                    "Nothing directly in center. Detected: $allNames."
                } else {
                    "No objects clearly identified directly ahead."
                }
            }

            QueryIntent.OBSTACLE_CHECK -> {
                val hazard = context.hazardAssessment
                if (hazard != null && hazard.primaryHazard != PrimaryHazardCategory.NONE && hazard.primaryHazard != PrimaryHazardCategory.UNKNOWN_CONDITION) {
                    hazard.spokenWarning ?: "Potential obstacle or hazard detected ahead."
                } else if (centerObjects.isNotEmpty()) {
                    val names = centerObjects.map { it.displayLabel }.distinct().joinToString(", ")
                    "Yes, $names detected ahead in your center path."
                } else {
                    "No immediate obstacles detected directly ahead in center path."
                }
            }

            QueryIntent.SPATIAL_LEFT -> {
                if (leftObjects.isNotEmpty()) {
                    val names = leftObjects.map { it.displayLabel }.distinct().joinToString(", ")
                    "On your left: $names."
                } else {
                    "No objects identified on your left."
                }
            }

            QueryIntent.SPATIAL_RIGHT -> {
                if (rightObjects.isNotEmpty()) {
                    val names = rightObjects.map { it.displayLabel }.distinct().joinToString(", ")
                    "On your right: $names."
                } else {
                    "No objects identified on your right."
                }
            }

            QueryIntent.PATH_STATUS -> {
                val walkable = context.pathAnalysis?.walkableRegions
                val hazard = context.hazardAssessment

                when {
                    hazard?.recommendation == FusedActionRecommendation.IMMEDIATE_STOP ->
                        "Path is blocked. Immediate stop is recommended."
                    walkable?.centerRegion == RegionStatus.BLOCKED ->
                        "Center path is blocked. Consider checking the sides."
                    walkable?.centerRegion == RegionStatus.OPEN ->
                        "Center path appears visually open."
                    else ->
                        "Path status is uncertain. Please proceed with caution."
                }
            }

            QueryIntent.HAZARD_CHECK -> {
                val hazard = context.hazardAssessment
                val vertical = context.pathAnalysis?.verticalTransitions ?: emptyList()

                if (hazard != null && hazard.primaryHazard != PrimaryHazardCategory.NONE && hazard.primaryHazard != PrimaryHazardCategory.UNKNOWN_CONDITION) {
                    hazard.spokenWarning ?: "Hazard detected: ${hazard.primaryHazard.name.replace("_", " ").lowercase()}."
                } else if (vertical.isNotEmpty()) {
                    val names = vertical.map { it.type.name.replace("_", " ").lowercase() }.joinToString(", ")
                    "Visual cues indicate: $names."
                } else {
                    "No stairs or elevated hazards identified in current view."
                }
            }

            QueryIntent.SCENE_SUMMARY -> {
                val objectCount = objects.size
                if (objectCount > 0) {
                    val distinctLabels = objects.map { it.displayLabel }.distinct().joinToString(", ")
                    "Scene contains $objectCount detected item${if (objectCount > 1) "s" else ""}: $distinctLabels."
                } else {
                    "Scene is open with no distinct objects identified."
                }
            }

            QueryIntent.UNKNOWN -> {
                "I didn't quite catch that. You can ask what is ahead, if there is an obstacle, or what is on your left or right."
            }
        }
    }
}
