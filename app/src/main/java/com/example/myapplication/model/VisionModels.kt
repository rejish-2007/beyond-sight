package com.example.myapplication.model

import kotlinx.serialization.Serializable

@Serializable
data class PathAnalysis(
    val type: String = "UNKNOWN",
    val forward: String = "uncertain",
    val left: String = "uncertain",
    val right: String = "uncertain"
)

@Serializable
data class GuidanceInfo(
    val state: String = "UNKNOWN",
    val reason: String = "Insufficient visual evidence",
    val requires_user_verification: Boolean = true
)

@Serializable
data class VisionAnalysisResult(
    val scene: String = "",
    val scene_summary: String? = null,
    val image_quality: String = "GOOD",
    val objects: List<DetectedObject> = emptyList(),
    val hazards: List<String> = emptyList(),
    val path: PathAnalysis? = null,
    val guidance: GuidanceInfo? = null,
    val speech: String? = null,
    val roadIntelligence: RoadIntelligenceResult? = null
) {
    val effectiveScene: String
        get() = speech?.takeIf { it.isNotBlank() }
            ?: scene_summary?.takeIf { it.isNotBlank() }
            ?: scene
}

@Serializable
data class DetectedObject(
    val trackingId: Int? = null,
    val `object`: String = "object",
    val label: String? = null,
    val confidence: Float = 0.8f,
    val position: String = "CENTER",
    val moving: Boolean = false,
    val movement: String? = null,
    val pathRisk: String = "UNKNOWN",
    val in_walking_path: String? = null,
    val boundingBox: List<Float>? = null,
    val bbox: List<Float>? = null,
    val source: String = "ML_KIT",
    val lastSeenTimestamp: Long = System.currentTimeMillis()
) {
    val displayLabel: String
        get() {
            val primary = label?.trim()
            if (!primary.isNullOrEmpty() && !primary.equals("UNKNOWN", ignoreCase = true)) return primary
            val obj = `object`.trim()
            if (obj.isNotEmpty() && !obj.equals("UNKNOWN", ignoreCase = true)) return obj
            return "object"
        }

    val effectiveBoundingBox: List<Float>?
        get() = boundingBox ?: bbox
}
