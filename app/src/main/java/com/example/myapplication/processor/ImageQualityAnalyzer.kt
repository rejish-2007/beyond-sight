package com.example.myapplication.processor

import android.graphics.Bitmap
import com.example.myapplication.model.ExposureCondition
import com.example.myapplication.model.ImageQualityStatus
import com.example.myapplication.model.QualityStatus
import kotlin.math.abs
import kotlin.math.sqrt

class ImageQualityAnalyzer {

    companion object {
        const val STALE_THRESHOLD_MS = 1000L
        const val BLUR_VARIANCE_THRESHOLD = 50.0f
        const val LOW_LIGHT_THRESHOLD = 30.0f
        const val HIGH_LIGHT_THRESHOLD = 225.0f
        const val OBSTRUCTION_STD_DEV_THRESHOLD = 8.0f
    }

    fun analyze(bitmap: Bitmap?, frameTimestampMs: Long = System.currentTimeMillis()): ImageQualityStatus {
        val now = System.currentTimeMillis()
        val frameAge = if (frameTimestampMs > 0) now - frameTimestampMs else 0L
        val isStale = frameAge > STALE_THRESHOLD_MS

        if (bitmap == null || bitmap.isRecycled || bitmap.width <= 0 || bitmap.height <= 0) {
            return ImageQualityStatus(
                status = QualityStatus.UNUSABLE,
                blurScore = 0f,
                isBlurry = true,
                brightnessScore = 0f,
                exposureCondition = ExposureCondition.LOW_LIGHT,
                isObstructed = true,
                frameTimestampMs = frameTimestampMs,
                frameAgeMs = frameAge,
                isStale = isStale,
                details = "Null or invalid frame bitmap"
            )
        }

        val width = bitmap.width
        val height = bitmap.height
        val step = 4

        // Sample grayscale intensities across frame
        var sumLuma = 0.0
        var sumSqLuma = 0.0
        var count = 0

        // For Laplacian sharpness calculation
        val sampledGridWidth = width / step
        val sampledGridHeight = height / step
        if (sampledGridWidth < 3 || sampledGridHeight < 3) {
            return ImageQualityStatus(
                status = QualityStatus.DEGRADED,
                blurScore = 0f,
                isBlurry = false,
                brightnessScore = 128f,
                exposureCondition = ExposureCondition.NORMAL,
                isObstructed = false,
                frameTimestampMs = frameTimestampMs,
                frameAgeMs = frameAge,
                isStale = isStale,
                details = "Frame resolution too low for analysis"
            )
        }

        val grid = Array(sampledGridHeight) { FloatArray(sampledGridWidth) }

        var gy = 0
        var y = 0
        while (y < height && gy < sampledGridHeight) {
            var gx = 0
            var x = 0
            while (x < width && gx < sampledGridWidth) {
                val pixel = bitmap.getPixel(x, y)
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF
                val luma = (0.299f * r + 0.587f * g + 0.114f * b)
                grid[gy][gx] = luma
                sumLuma += luma
                sumSqLuma += (luma * luma)
                count++
                x += step
                gx++
            }
            y += step
            gy++
        }

        if (count == 0) {
            return ImageQualityStatus(status = QualityStatus.UNUSABLE, details = "No samples collected")
        }

        val meanBrightness = (sumLuma / count).toFloat()
        val varianceBrightness = (sumSqLuma / count) - (meanBrightness * meanBrightness)
        val stdDevBrightness = sqrt(if (varianceBrightness > 0) varianceBrightness else 0.0).toFloat()

        val isObstructed = stdDevBrightness < OBSTRUCTION_STD_DEV_THRESHOLD

        val exposureCondition = when {
            meanBrightness < LOW_LIGHT_THRESHOLD -> ExposureCondition.LOW_LIGHT
            meanBrightness > HIGH_LIGHT_THRESHOLD -> ExposureCondition.OVEREXPOSED
            stdDevBrightness > 80f && meanBrightness > 190f -> ExposureCondition.GLARE
            else -> ExposureCondition.NORMAL
        }

        // Discrete Laplacian variance on sampled grid
        var laplacianSum = 0.0
        var laplacianSqSum = 0.0
        var lapCount = 0

        for (r in 1 until sampledGridHeight - 1) {
            for (c in 1 until sampledGridWidth - 1) {
                val center = grid[r][c]
                val lap = (grid[r - 1][c] + grid[r + 1][c] + grid[r][c - 1] + grid[r][c + 1]) - (4 * center)
                laplacianSum += lap
                laplacianSqSum += (lap * lap)
                lapCount++
            }
        }

        val laplacianVariance = if (lapCount > 0) {
            val meanLap = laplacianSum / lapCount
            ((laplacianSqSum / lapCount) - (meanLap * meanLap)).toFloat()
        } else {
            0f
        }

        val isBlurry = laplacianVariance < BLUR_VARIANCE_THRESHOLD

        val status = when {
            isStale || isObstructed -> QualityStatus.UNUSABLE
            isBlurry || exposureCondition != ExposureCondition.NORMAL -> QualityStatus.DEGRADED
            else -> QualityStatus.ADEQUATE
        }

        val details = buildString {
            if (isStale) append("Stale frame (${frameAge}ms). ")
            if (isObstructed) append("Lens potentially obstructed/uniform field. ")
            if (isBlurry) append("Blur detected (score ${"%.1f".format(laplacianVariance)}). ")
            if (exposureCondition != ExposureCondition.NORMAL) append("Exposure issue: $exposureCondition. ")
            if (isEmpty()) append("Image quality normal.")
        }.trim()

        return ImageQualityStatus(
            status = status,
            blurScore = laplacianVariance,
            isBlurry = isBlurry,
            brightnessScore = meanBrightness,
            exposureCondition = exposureCondition,
            isObstructed = isObstructed,
            frameTimestampMs = frameTimestampMs,
            frameAgeMs = frameAge,
            isStale = isStale,
            details = details
        )
    }
}
