package com.example.myapplication.processor

import android.util.Log
import com.example.myapplication.model.*
import com.example.myapplication.sensor.SensorHardwareStatus
import com.example.myapplication.sensor.SensorReading

/**
 * PrimaryHazardCategory defines the prioritized hierarchy of real-world walking hazards.
 */
enum class PrimaryHazardCategory {
    STAIRS_DOWN,             // Priority 1: Extreme fall hazard
    DROP_OFF_SUSPECTED,      // Priority 2: Ledge / platform edge
    MOVING_VEHICLE,          // Priority 3: Collision risk
    MOVING_PERSON,           // Priority 4: Pedestrian collision
    STATIC_CENTER_OBSTACLE,  // Priority 5: Center path blockage
    PATH_OBSTRUCTED,         // Priority 6: General corridor blockage
    STAIRS_UP,               // Priority 7: Ascending transition
    RAMP,                    // Priority 8: Incline transition
    POOR_ENVIRONMENT,        // Priority 9: Blur, darkness, obstruction
    UNKNOWN_CONDITION,       // Insufficient evidence
    NONE                     // No detected hazards
}

/**
 * FusedActionRecommendation communicates unambiguous, safety-critical navigation advice.
 */
enum class FusedActionRecommendation {
    IMMEDIATE_STOP,
    PROCEED_WITH_CAUTION,
    ALTERNATIVE_SUGGESTED,
    CLEAR_TO_PROCEED,
    UNCERTAIN_PAUSE_AND_VERIFY
}

/**
 * FusedHazardAssessment encapsulates the multi-source perception audit and final recommendation.
 */
data class FusedHazardAssessment(
    val timestampMs: Long,
    val primaryHazard: PrimaryHazardCategory,
    val recommendation: FusedActionRecommendation,
    val confidence: Float,
    val spatialZone: String,
    val evidenceSources: List<String>,
    val supportingObservations: List<String>,
    val conflictingObservations: List<String>,
    val spokenWarning: String?,
    val reasonForUncertainty: String? = null
)

/**
 * HazardAssessmentFuser synthesizes YOLO detections, semantic segmentation, comprehensive path analysis,
 * temporal scene memory, and sensor telemetry into a single prioritized hazard assessment.
 */
class HazardAssessmentFuser {

    companion object {
        private const val TAG = "HazardAssessmentFuser"
        private const val MAX_FRAME_AGE_MS = 500L
    }

    /**
     * Fuses multi-modal observations into an actionable hazard assessment.
     */
    fun evaluate(
        detectedObjects: List<DetectedObject> = emptyList(),
        pathAnalysisResult: PathAnalysisResult? = null,
        temporalSceneReport: SceneChangeReport? = null,
        segmentationResult: SegmentationMaskResult? = null,
        sensorHardwareStatus: SensorHardwareStatus = SensorHardwareStatus.SENSOR_NOT_CONFIGURED,
        sensorReading: SensorReading? = null,
        frameAgeMs: Long = 0L
    ): FusedHazardAssessment {
        val now = System.currentTimeMillis()
        val evidenceSources = mutableListOf<String>()
        val supporting = mutableListOf<String>()
        val conflicting = mutableListOf<String>()

        // RULE 1: Freshness & Perception Quality Guard
        if (frameAgeMs > MAX_FRAME_AGE_MS) {
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.UNKNOWN_CONDITION,
                recommendation = FusedActionRecommendation.UNCERTAIN_PAUSE_AND_VERIFY,
                confidence = 0.2f,
                spatialZone = "FULL_WIDTH",
                evidenceSources = listOf("FrameFreshnessGuard"),
                supportingObservations = emptyList(),
                conflictingObservations = listOf("Frame age $frameAgeMs ms exceeds $MAX_FRAME_AGE_MS ms threshold"),
                spokenWarning = "Camera frame is delayed. Please pause and verify surroundings.",
                reasonForUncertainty = "Stale frame age: $frameAgeMs ms"
            )
        }

        // Check image quality
        if (pathAnalysisResult?.imageQuality?.status == QualityStatus.UNUSABLE ||
            pathAnalysisResult?.systemHealth?.state == PathSystemState.LOW_IMAGE_QUALITY ||
            pathAnalysisResult?.systemHealth?.state == PathSystemState.VIEW_OBSTRUCTED
        ) {
            val reason = pathAnalysisResult.systemHealth.summary
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.POOR_ENVIRONMENT,
                recommendation = FusedActionRecommendation.UNCERTAIN_PAUSE_AND_VERIFY,
                confidence = 0.25f,
                spatialZone = "FULL_WIDTH",
                evidenceSources = listOf("ImageQualityAnalyzer"),
                supportingObservations = listOf(reason),
                conflictingObservations = emptyList(),
                spokenWarning = "Camera view is unclear or obstructed. Unable to assess walking path.",
                reasonForUncertainty = reason
            )
        }

        // RULE 2: Sensor Hardware Verification
        if (sensorHardwareStatus == SensorHardwareStatus.SENSOR_UNAVAILABLE ||
            sensorHardwareStatus == SensorHardwareStatus.PERCEPTION_FAILURE
        ) {
            // Configured sensor is disconnected/failing: preserve uncertainty, do NOT assume safe
            conflicting.add("Sensor hardware expected but disconnected/stale")
        } else if (sensorHardwareStatus == SensorHardwareStatus.HAZARD_DETECTED) {
            evidenceSources.add("ProximitySensor")
            val dist = sensorReading?.distanceCm ?: -1f
            supporting.add("Obstacle detected within ${dist.toInt()}cm by sensor")
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.STATIC_CENTER_OBSTACLE,
                recommendation = FusedActionRecommendation.IMMEDIATE_STOP,
                confidence = 0.95f,
                spatialZone = "CENTER",
                evidenceSources = evidenceSources,
                supportingObservations = supporting,
                conflictingObservations = conflicting,
                spokenWarning = "Warning: close obstacle detected within ${dist.toInt()} centimeters.",
                reasonForUncertainty = null
            )
        }

        // RULE 3: Priority 1 â€” Downward Stairs (Extreme Fall Hazard)
        val verticalTransitions = pathAnalysisResult?.verticalTransitions ?: emptyList()
        val stairsDown = verticalTransitions.firstOrNull { it.type == VerticalTransitionType.STAIRS_DOWN }
        if (stairsDown != null) {
            evidenceSources.add("VerticalTransitionAnalyzer")
            supporting.add(stairsDown.details ?: "Descending stairs detected")
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.STAIRS_DOWN,
                recommendation = FusedActionRecommendation.IMMEDIATE_STOP,
                confidence = stairsDown.confidence,
                spatialZone = stairsDown.location.name,
                evidenceSources = evidenceSources,
                supportingObservations = supporting,
                conflictingObservations = conflicting,
                spokenWarning = "Caution: visual cues suggest descending stairs ahead. Please pause and verify.",
                reasonForUncertainty = null
            )
        }

        // RULE 4: Priority 2 â€” Drop-off / Ledge Hazard
        val dropOff = verticalTransitions.firstOrNull { it.type == VerticalTransitionType.DROP_OFF_SUSPECTED }
        if (dropOff != null) {
            evidenceSources.add("VerticalTransitionAnalyzer")
            supporting.add(dropOff.details ?: "Potential drop-off detected")
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.DROP_OFF_SUSPECTED,
                recommendation = FusedActionRecommendation.IMMEDIATE_STOP,
                confidence = dropOff.confidence,
                spatialZone = "FULL_WIDTH",
                evidenceSources = evidenceSources,
                supportingObservations = supporting,
                conflictingObservations = conflicting,
                spokenWarning = "Warning: potential drop-off or ledge detected ahead. Please stop and check.",
                reasonForUncertainty = null
            )
        }

        // RULE 5: Priority 3 & 4 â€” Moving Vehicles & Moving Pedestrians
        for (obj in detectedObjects) {
            val labelLower = obj.displayLabel.lowercase()
            val isCenter = obj.position.contains("center", ignoreCase = true)
            val isApproaching = obj.moving || obj.movement?.contains("approaching", ignoreCase = true) == true ||
                    obj.pathRisk.contains("high", ignoreCase = true) || obj.pathRisk.contains("critical", ignoreCase = true)

            if (labelLower.contains("car") || labelLower.contains("vehicle") || labelLower.contains("truck") || labelLower.contains("bus")) {
                if (isApproaching || isCenter) {
                    evidenceSources.add("ObjectDetector")
                    supporting.add("Vehicle approaching in ${obj.position}")
                    return FusedHazardAssessment(
                        timestampMs = now,
                        primaryHazard = PrimaryHazardCategory.MOVING_VEHICLE,
                        recommendation = FusedActionRecommendation.IMMEDIATE_STOP,
                        confidence = obj.confidence,
                        spatialZone = obj.position.uppercase(),
                        evidenceSources = evidenceSources,
                        supportingObservations = supporting,
                        conflictingObservations = conflicting,
                        spokenWarning = "Warning: vehicle detected at ${obj.position.uppercase()}.",
                        reasonForUncertainty = null
                    )
                }
            }

            if (labelLower.contains("person") || labelLower.contains("pedestrian")) {
                if (isApproaching && isCenter) {
                    evidenceSources.add("ObjectDetector")
                    supporting.add("Pedestrian approaching center path")
                    return FusedHazardAssessment(
                        timestampMs = now,
                        primaryHazard = PrimaryHazardCategory.MOVING_PERSON,
                        recommendation = FusedActionRecommendation.PROCEED_WITH_CAUTION,
                        confidence = obj.confidence,
                        spatialZone = "CENTER",
                        evidenceSources = evidenceSources,
                        supportingObservations = supporting,
                        conflictingObservations = conflicting,
                        spokenWarning = "Pedestrian approaching ahead.",
                        reasonForUncertainty = null
                    )
                }
            }
        }

        // RULE 6: Priority 5 â€” Center Obstacle / Blocked Corridor
        val centerBlockedFromObjects = detectedObjects.any {
            it.position.contains("center", ignoreCase = true) &&
                    (it.pathRisk.contains("medium", ignoreCase = true) || it.pathRisk.contains("high", ignoreCase = true))
        }
        val centerBlockedFromSegmentation = segmentationResult?.centerFloorFraction?.let { it < 0.25f } == true
        val centerBlockedFromPath = pathAnalysisResult?.walkableRegions?.centerRegion == RegionStatus.BLOCKED

        if (centerBlockedFromObjects || centerBlockedFromSegmentation || centerBlockedFromPath) {
            evidenceSources.add("WalkableRegionAnalyzer")
            val leftOpen = pathAnalysisResult?.walkableRegions?.leftRegion == RegionStatus.OPEN ||
                    (segmentationResult?.leftFloorFraction ?: 0f) > 0.45f
            val rightOpen = pathAnalysisResult?.walkableRegions?.rightRegion == RegionStatus.OPEN ||
                    (segmentationResult?.rightFloorFraction ?: 0f) > 0.45f

            val altAdvice = when {
                leftOpen -> "Center path is blocked. Left side appears visually open."
                rightOpen -> "Center path is blocked. Right side appears visually open."
                else -> "Path appears blocked ahead. Please stop and verify surroundings."
            }

            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.STATIC_CENTER_OBSTACLE,
                recommendation = if (leftOpen || rightOpen) FusedActionRecommendation.ALTERNATIVE_SUGGESTED else FusedActionRecommendation.IMMEDIATE_STOP,
                confidence = 0.85f,
                spatialZone = "CENTER",
                evidenceSources = evidenceSources,
                supportingObservations = listOf("Center corridor obstructed"),
                conflictingObservations = conflicting,
                spokenWarning = altAdvice,
                reasonForUncertainty = null
            )
        }

        // RULE 7: Upward Stairs or Ramps (Non-Critical Transitions)
        val stairsUp = verticalTransitions.firstOrNull { it.type == VerticalTransitionType.STAIRS_UP }
        if (stairsUp != null) {
            evidenceSources.add("VerticalTransitionAnalyzer")
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.STAIRS_UP,
                recommendation = FusedActionRecommendation.PROCEED_WITH_CAUTION,
                confidence = stairsUp.confidence,
                spatialZone = "CENTER",
                evidenceSources = evidenceSources,
                supportingObservations = listOf(stairsUp.details ?: "Ascending stairs detected"),
                conflictingObservations = conflicting,
                spokenWarning = "Visual cues suggest ascending stairs ahead.",
                reasonForUncertainty = null
            )
        }

        // RULE 8: Visually Open Corridor (Never guarantee physical safety)
        val isCorridorOpen = pathAnalysisResult?.walkableRegions?.corridorState == CorridorState.WIDE ||
                pathAnalysisResult?.walkableRegions?.corridorState == CorridorState.NARROW ||
                (segmentationResult?.inferredCorridorState == CorridorState.WIDE)

        if (isCorridorOpen && pathAnalysisResult?.walkableRegions?.centerRegion == RegionStatus.OPEN) {
            evidenceSources.add("MultiModalFusion")
            return FusedHazardAssessment(
                timestampMs = now,
                primaryHazard = PrimaryHazardCategory.NONE,
                recommendation = FusedActionRecommendation.CLEAR_TO_PROCEED,
                confidence = pathAnalysisResult.overallConfidence,
                spatialZone = "CENTER",
                evidenceSources = evidenceSources,
                supportingObservations = listOf("Center path visually open", "No critical hazards identified"),
                conflictingObservations = conflicting,
                spokenWarning = "Center path appears visually open.",
                reasonForUncertainty = null
            )
        }

        // Fallback: Conservative Uncertainty
        return FusedHazardAssessment(
            timestampMs = now,
            primaryHazard = PrimaryHazardCategory.UNKNOWN_CONDITION,
            recommendation = FusedActionRecommendation.UNCERTAIN_PAUSE_AND_VERIFY,
            confidence = 0.50f,
            spatialZone = "CENTER",
            evidenceSources = listOf("ConservativeFallback"),
            supportingObservations = emptyList(),
            conflictingObservations = conflicting,
            spokenWarning = "Path condition is uncertain. Please proceed with caution.",
            reasonForUncertainty = "Insufficient visual agreement across detectors"
        )
    }
}
