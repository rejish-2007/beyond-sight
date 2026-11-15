package com.example.myapplication.processor

import android.graphics.Bitmap
import android.graphics.Color
import com.example.myapplication.model.CorridorState
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.WalkableRegionInfo
import kotlin.math.max

/**
 * SegmentationClass definitions for semantic floor/obstacle segmentation.
 */
enum class SegmentationClass(val classId: Int, val label: String) {
    BACKGROUND(0, "background"),
    WALKABLE_FLOOR(1, "walkable_floor"),
    OBSTACLE(2, "obstacle"),
    UNKNOWN(3, "unknown")
}

/**
 * SegmentationMaskResult encapsulates the parsed pixel mask, lane fractions, and metrics.
 */
data class SegmentationMaskResult(
    val width: Int,
    val height: Int,
    val classMask: Array<IntArray>,
    val floorAreaFraction: Float,
    val leftFloorFraction: Float,
    val centerFloorFraction: Float,
    val rightFloorFraction: Float,
    val meanConfidence: Float,
    val inferredCorridorState: CorridorState
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false
        other as SegmentationMaskResult
        return width == other.width && height == other.height &&
                floorAreaFraction == other.floorAreaFraction &&
                inferredCorridorState == other.inferredCorridorState
    }

    override fun hashCode(): Int {
        var result = width
        result = 31 * result + height
        result = 31 * result + floorAreaFraction.hashCode()
        result = 31 * result + inferredCorridorState.hashCode()
        return result
    }
}

/**
 * WalkableSegmentationAnalyzer provides model-based semantic segmentation for walkable ground,
 * replacing naive brightness heuristics with robust pixel-level floor and obstacle classification.
 */
class WalkableSegmentationAnalyzer(
    val inputWidth: Int = 256,
    val inputHeight: Int = 256,
    val floorConfidenceThreshold: Float = 0.50f
) {
    companion object {
        private const val TAG = "WalkableSegmentation"
    }

    /**
     * Evaluates a class mask against a ground truth mask and calculates the
     * Intersection over Union (IoU) metric for the specified target class.
     */
    fun computeIoU(
        predictedMask: Array<IntArray>,
        groundTruthMask: Array<IntArray>,
        targetClassId: Int = SegmentationClass.WALKABLE_FLOOR.classId
    ): Float {
        val h = minOf(predictedMask.size, groundTruthMask.size)
        if (h == 0) return 0f
        val w = minOf(predictedMask[0].size, groundTruthMask[0].size)
        if (w == 0) return 0f

        var intersection = 0
        var union = 0

        for (y in 0 until h) {
            for (x in 0 until w) {
                val p = predictedMask[y][x]
                val g = groundTruthMask[y][x]

                val isPred = (p == targetClassId)
                val isGt = (g == targetClassId)

                if (isPred && isGt) intersection++
                if (isPred || isGt) union++
            }
        }

        return if (union > 0) intersection.toFloat() / union.toFloat() else 0f
    }

    /**
     * Decodes a model probability tensor [H, W, NumClasses] into a class mask and calculates lane fractions.
     */
    fun decodeProbabilities(
        probabilities: Array<Array<FloatArray>>
    ): SegmentationMaskResult {
        val h = probabilities.size
        val w = probabilities[0].size
        val numClasses = probabilities[0][0].size

        val mask = Array(h) { IntArray(w) }
        var totalFloorPixels = 0
        var leftFloorPixels = 0
        var centerFloorPixels = 0
        var rightFloorPixels = 0
        var confSum = 0f

        val leftBoundary = w / 3
        val rightBoundary = 2 * w / 3

        for (y in 0 until h) {
            for (x in 0 until w) {
                var bestScore = 0f
                var bestClass = SegmentationClass.BACKGROUND.classId

                for (c in 0 until numClasses) {
                    val score = probabilities[y][x][c]
                    if (score > bestScore) {
                        bestScore = score
                        bestClass = c
                    }
                }

                mask[y][x] = bestClass
                confSum += bestScore

                if (bestClass == SegmentationClass.WALKABLE_FLOOR.classId) {
                    totalFloorPixels++
                    when {
                        x < leftBoundary -> leftFloorPixels++
                        x > rightBoundary -> rightFloorPixels++
                        else -> centerFloorPixels++
                    }
                }
            }
        }

        val totalPixels = (w * h).toFloat()
        val lanePixels = totalPixels / 3f

        val totalFloorFrac = totalFloorPixels / totalPixels
        val leftFloorFrac = (leftFloorPixels / lanePixels).coerceIn(0f, 1f)
        val centerFloorFrac = (centerFloorPixels / lanePixels).coerceIn(0f, 1f)
        val rightFloorFrac = (rightFloorPixels / lanePixels).coerceIn(0f, 1f)

        val corridorState = when {
            centerFloorFrac < 0.20f -> CorridorState.BLOCKED
            leftFloorFrac > 0.50f && centerFloorFrac > 0.50f && rightFloorFrac > 0.50f -> CorridorState.WIDE
            centerFloorFrac > 0.40f && (leftFloorFrac < 0.25f || rightFloorFrac < 0.25f) -> CorridorState.NARROW
            else -> CorridorState.RESTRICTED
        }

        return SegmentationMaskResult(
            width = w,
            height = h,
            classMask = mask,
            floorAreaFraction = totalFloorFrac,
            leftFloorFraction = leftFloorFrac,
            centerFloorFraction = centerFloorFrac,
            rightFloorFraction = rightFloorFrac,
            meanConfidence = confSum / totalPixels,
            inferredCorridorState = corridorState
        )
    }

    /**
     * Converts the segmentation result into a WalkableRegionInfo for seamless integration
     * with the existing path-analysis pipeline.
     */
    fun toWalkableRegionInfo(result: SegmentationMaskResult): WalkableRegionInfo {
        val leftStatus = when {
            result.leftFloorFraction > 0.45f -> RegionStatus.OPEN
            result.leftFloorFraction > 0.20f -> RegionStatus.CONSTRAINED
            else -> RegionStatus.BLOCKED
        }

        val centerStatus = when {
            result.centerFloorFraction > 0.45f -> RegionStatus.OPEN
            result.centerFloorFraction > 0.20f -> RegionStatus.CONSTRAINED
            else -> RegionStatus.BLOCKED
        }

        val rightStatus = when {
            result.rightFloorFraction > 0.45f -> RegionStatus.OPEN
            result.rightFloorFraction > 0.20f -> RegionStatus.CONSTRAINED
            else -> RegionStatus.BLOCKED
        }

        val hasBoundary = result.leftFloorFraction != result.centerFloorFraction ||
                result.rightFloorFraction != result.centerFloorFraction

        return WalkableRegionInfo(
            leftRegion = leftStatus,
            centerRegion = centerStatus,
            rightRegion = rightStatus,
            corridorState = result.inferredCorridorState,
            estimatedGroundAreaFraction = result.floorAreaFraction,
            hasVisiblePathBoundary = hasBoundary,
            notes = "Semantic segmentation: floorArea=${(result.floorAreaFraction * 100).toInt()}% " +
                    "[Left=${(result.leftFloorFraction * 100).toInt()}%, " +
                    "Center=${(result.centerFloorFraction * 100).toInt()}%, " +
                    "Right=${(result.rightFloorFraction * 100).toInt()}%]"
        )
    }
}
