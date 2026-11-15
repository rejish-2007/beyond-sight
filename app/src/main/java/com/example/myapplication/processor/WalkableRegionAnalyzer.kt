package com.example.myapplication.processor

import android.graphics.Bitmap
import com.example.myapplication.model.CorridorState
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.WalkableRegionInfo

class WalkableRegionAnalyzer {

    data class LaneObstacleState(
        var leftBlocked: Boolean = false,
        var leftConstrained: Boolean = false,
        var centerBlocked: Boolean = false,
        var centerConstrained: Boolean = false,
        var rightBlocked: Boolean = false,
        var rightConstrained: Boolean = false
    )

    fun analyze(
        bitmap: Bitmap?,
        detectedObjects: List<DetectedObject> = emptyList(),
        isImageDegradedOrUnusable: Boolean = false
    ): WalkableRegionInfo {
        if (isImageDegradedOrUnusable) {
            return WalkableRegionInfo(
                leftRegion = RegionStatus.UNKNOWN,
                centerRegion = RegionStatus.UNKNOWN,
                rightRegion = RegionStatus.UNKNOWN,
                corridorState = CorridorState.UNKNOWN,
                estimatedGroundAreaFraction = 0f,
                hasVisiblePathBoundary = false,
                notes = "Image quality inadequate for walkable region analysis"
            )
        }

        val laneState = evaluateObstacles(detectedObjects)

        // Visual floor homogeneity & boundary analysis from lower 40% of bitmap
        var groundFraction = 0.6f
        var hasPathBoundary = false

        if (bitmap != null && !bitmap.isRecycled && bitmap.width > 20 && bitmap.height > 20) {
            val visualAssessment = analyzeGroundVisuals(bitmap)
            groundFraction = visualAssessment.first
            hasPathBoundary = visualAssessment.second
        }

        val leftStatus = when {
            laneState.leftBlocked -> RegionStatus.BLOCKED
            laneState.leftConstrained -> RegionStatus.CONSTRAINED
            else -> RegionStatus.OPEN
        }

        val centerStatus = when {
            laneState.centerBlocked -> RegionStatus.BLOCKED
            laneState.centerConstrained -> RegionStatus.CONSTRAINED
            else -> RegionStatus.OPEN
        }

        val rightStatus = when {
            laneState.rightBlocked -> RegionStatus.BLOCKED
            laneState.rightConstrained -> RegionStatus.CONSTRAINED
            else -> RegionStatus.OPEN
        }

        val corridorState = when {
            centerStatus == RegionStatus.BLOCKED && leftStatus == RegionStatus.BLOCKED && rightStatus == RegionStatus.BLOCKED ->
                CorridorState.BLOCKED
            centerStatus == RegionStatus.BLOCKED ->
                CorridorState.RESTRICTED
            leftStatus == RegionStatus.OPEN && centerStatus == RegionStatus.OPEN && rightStatus == RegionStatus.OPEN ->
                CorridorState.WIDE
            (leftStatus == RegionStatus.BLOCKED || rightStatus == RegionStatus.BLOCKED) && centerStatus == RegionStatus.OPEN ->
                CorridorState.NARROW
            else ->
                CorridorState.RESTRICTED
        }

        val notes = buildString {
            append("Lanes: [Left=$leftStatus, Center=$centerStatus, Right=$rightStatus]. ")
            append("Corridor: $corridorState. ")
            if (hasPathBoundary) append("Visible side boundaries detected. ")
        }.trim()

        return WalkableRegionInfo(
            leftRegion = leftStatus,
            centerRegion = centerStatus,
            rightRegion = rightStatus,
            corridorState = corridorState,
            estimatedGroundAreaFraction = groundFraction,
            hasVisiblePathBoundary = hasPathBoundary,
            notes = notes
        )
    }

    private fun evaluateObstacles(detectedObjects: List<DetectedObject>): LaneObstacleState {
        val state = LaneObstacleState()

        for (obj in detectedObjects) {
            val box = obj.boundingBox ?: obj.bbox
            if (box != null && box.size >= 4) {
                // Format: [ymin, xmin, ymax, xmax] or [xmin, ymin, xmax, ymax]
                // We normalize assuming coordinates in 0.0 .. 1.0
                val yBottom = maxOf(box[0], box[2])
                val xMin = minOf(box[1], box[3])
                val xMax = maxOf(box[1], box[3])
                val width = xMax - xMin

                // Only consider objects in lower 65% of field of view (walking hazard zone)
                if (yBottom > 0.35f) {
                    val overlapLeft = calculateOverlap(xMin, xMax, 0.0f, 0.33f)
                    val overlapCenter = calculateOverlap(xMin, xMax, 0.33f, 0.67f)
                    val overlapRight = calculateOverlap(xMin, xMax, 0.67f, 1.0f)

                    if (overlapLeft > 0.10f || (xMin < 0.33f && xMax > 0.0f && width > 0.2f)) {
                        if (yBottom > 0.65f) state.leftBlocked = true else state.leftConstrained = true
                    }
                    if (overlapCenter > 0.10f || (xMin < 0.67f && xMax > 0.33f && width > 0.2f)) {
                        if (yBottom > 0.65f) state.centerBlocked = true else state.centerConstrained = true
                    }
                    if (overlapRight > 0.10f || (xMin < 1.0f && xMax > 0.67f && width > 0.2f)) {
                        if (yBottom > 0.65f) state.rightBlocked = true else state.rightConstrained = true
                    }
                }
            } else {
                // If bounding box missing, use string position
                val pos = obj.position.uppercase()
                when {
                    pos.contains("LEFT") -> state.leftConstrained = true
                    pos.contains("RIGHT") -> state.rightConstrained = true
                    pos.contains("CENTER") || pos.contains("AHEAD") -> state.centerConstrained = true
                }
            }
        }

        return state
    }

    private fun calculateOverlap(min1: Float, max1: Float, min2: Float, max2: Float): Float {
        val intersectMin = maxOf(min1, min2)
        val intersectMax = minOf(max1, max2)
        val intersect = maxOf(0f, intersectMax - intersectMin)
        val span = max2 - min2
        return if (span > 0) intersect / span else 0f
    }

    private fun analyzeGroundVisuals(bitmap: Bitmap): Pair<Float, Boolean> {
        val w = bitmap.width
        val h = bitmap.height
        val startY = (h * 0.65f).toInt()
        val step = 8
        var leftLuma = 0L
        var centerLuma = 0L
        var rightLuma = 0L
        var count = 0

        var y = startY
        while (y < h) {
            var x = 0
            while (x < w) {
                val p = bitmap.getPixel(x, y)
                val luma = ((p shr 16 and 0xFF) + (p shr 8 and 0xFF) + (p and 0xFF)) / 3
                when {
                    x < w / 3 -> leftLuma += luma
                    x > 2 * w / 3 -> rightLuma += luma
                    else -> centerLuma += luma
                }
                count++
                x += step
            }
            y += step
        }

        val perSec = if (count > 0) count / 3 else 1
        val avgL = leftLuma.toFloat() / perSec
        val avgC = centerLuma.toFloat() / perSec
        val avgR = rightLuma.toFloat() / perSec

        // Sharp contrast between center ground and left/right edges indicates visible corridor boundaries/walls
        val hasBoundary = kotlin.math.abs(avgL - avgC) > 30f || kotlin.math.abs(avgR - avgC) > 30f
        return Pair(0.7f, hasBoundary)
    }
}
