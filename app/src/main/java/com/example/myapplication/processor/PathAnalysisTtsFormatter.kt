package com.example.myapplication.processor

import com.example.myapplication.model.DirectionChoice
import com.example.myapplication.model.PathAnalysisResult
import com.example.myapplication.model.PathSystemState
import com.example.myapplication.model.QualityStatus
import com.example.myapplication.model.VerticalTransitionType

class PathAnalysisTtsFormatter {

    private var lastSpokenText: String = ""
    private var lastSpokenTimestampMs: Long = 0L
    private var lastCriticalAlert: Boolean = false

    companion object {
        private const val MIN_REPEAT_INTERVAL_MS = 4000L
        private const val CRITICAL_REPEAT_INTERVAL_MS = 2500L
    }

    @Synchronized
    fun formatAdvice(result: PathAnalysisResult): String? {
        // 1. Check for unusable image quality
        if (result.imageQuality.status == QualityStatus.UNUSABLE ||
            result.systemHealth.state == PathSystemState.LOW_IMAGE_QUALITY ||
            result.systemHealth.state == PathSystemState.VIEW_OBSTRUCTED
        ) {
            val text = "Camera view is unclear or obstructed. Unable to assess walking path."
            return filterRepetition(text, isCritical = false)
        }

        // 2. High-urgency vertical hazard priority (descending stairs, drop-offs)
        val criticalVertical = result.verticalTransitions.firstOrNull { it.requiresImmediateCaution }
        if (criticalVertical != null) {
            val warning = when (criticalVertical.type) {
                VerticalTransitionType.STAIRS_DOWN ->
                    "Caution: visual cues suggest descending stairs ahead. Please pause and verify."
                VerticalTransitionType.DROP_OFF_SUSPECTED ->
                    "Warning: potential drop-off or ledge detected ahead. Please stop and check."
                VerticalTransitionType.KERB_OR_STEP ->
                    "Caution: step or kerb edge visible ahead."
                else ->
                    "Caution: vertical change in path ahead. Please verify."
            }
            return filterRepetition(warning, isCritical = true)
        }

        // 3. Blocked path across all candidate directions
        val topDirection = result.candidateDirections.firstOrNull()
        if (topDirection?.direction == DirectionChoice.STOP_AND_VERIFY) {
            val text = "Path appears blocked ahead. Please stop and verify surroundings."
            return filterRepetition(text, isCritical = true)
        }

        // 4. Center blocked with alternative directions
        val centerObj = result.walkableRegions.centerRegion
        if (centerObj == com.example.myapplication.model.RegionStatus.BLOCKED) {
            val text = when {
                result.walkableRegions.leftRegion == com.example.myapplication.model.RegionStatus.OPEN ->
                    "Center path is blocked. Left side appears visually open."
                result.walkableRegions.rightRegion == com.example.myapplication.model.RegionStatus.OPEN ->
                    "Center path is blocked. Right side appears visually open."
                else ->
                    "Obstacle ahead in center path. Corridor is restricted."
            }
            return filterRepetition(text, isCritical = false)
        }

        // 5. Ascending stairs or ramps
        val ascendingVertical = result.verticalTransitions.firstOrNull {
            it.type == VerticalTransitionType.STAIRS_UP || it.type == VerticalTransitionType.RAMP_UP
        }
        if (ascendingVertical != null) {
            val text = when (ascendingVertical.type) {
                VerticalTransitionType.STAIRS_UP -> "Visual cues suggest ascending stairs ahead."
                VerticalTransitionType.RAMP_UP -> "Visual cues suggest an upward ramp ahead."
                else -> "Incline ahead."
            }
            return filterRepetition(text, isCritical = false)
        }

        // 6. Surface hazards (cracks, slippery appearance)
        val surfaceHazard = result.surfaceHazards.firstOrNull { it.type != com.example.myapplication.model.SurfaceHazardType.NONE }
        if (surfaceHazard != null) {
            val text = when (surfaceHazard.type) {
                com.example.myapplication.model.SurfaceHazardType.POTENTIAL_SLIP_OR_WET ->
                    "Surface appears reflective or potentially wet."
                com.example.myapplication.model.SurfaceHazardType.UNEVEN_SURFACE,
                com.example.myapplication.model.SurfaceHazardType.CRACK_OR_DEPRESSION ->
                    "Surface appears uneven ahead."
                com.example.myapplication.model.SurfaceHazardType.LOOSE_MATERIAL_SUSPECTED ->
                    "Loose materials or debris visible on ground."
                com.example.myapplication.model.SurfaceHazardType.TACTILE_PAVING ->
                    "Tactile paving detected on ground."
                else -> null
            }
            if (text != null) {
                return filterRepetition(text, isCritical = false)
            }
        }

        // 7. General corridor opening
        val corridorText = when (result.junctionGeometry.type) {
            com.example.myapplication.model.JunctionType.DOORWAY_OR_PASSAGE ->
                "Doorway entrance ahead. Center appears unblocked."
            com.example.myapplication.model.JunctionType.LEFT_TURN ->
                "Path appears to turn left."
            com.example.myapplication.model.JunctionType.RIGHT_TURN ->
                "Path appears to turn right."
            com.example.myapplication.model.JunctionType.T_JUNCTION ->
                "T-junction observed ahead."
            com.example.myapplication.model.JunctionType.STRAIGHT_PATH ->
                "Center path appears visually open."
            else ->
                "Path appears open ahead."
        }
        return filterRepetition(corridorText, isCritical = false)
    }

    private fun filterRepetition(text: String, isCritical: Boolean): String? {
        val now = System.currentTimeMillis()
        val interval = if (isCritical) CRITICAL_REPEAT_INTERVAL_MS else MIN_REPEAT_INTERVAL_MS

        if (text == lastSpokenText && (now - lastSpokenTimestampMs) < interval) {
            return null
        }

        // If newly critical, speak immediately even if previously non-critical text was spoken
        if (isCritical && !lastCriticalAlert && (now - lastSpokenTimestampMs) < interval && text != lastSpokenText) {
            lastSpokenText = text
            lastSpokenTimestampMs = now
            lastCriticalAlert = true
            return text
        }

        lastSpokenText = text
        lastSpokenTimestampMs = now
        lastCriticalAlert = isCritical
        return text
    }

    fun reset() {
        lastSpokenText = ""
        lastSpokenTimestampMs = 0L
        lastCriticalAlert = false
    }
}
