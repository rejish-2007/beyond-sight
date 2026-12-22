package com.example.myapplication.processor

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.example.myapplication.model.IntersectionType
import com.example.myapplication.model.PathSafety
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.RoadState

class RoadTrajectoryAnalyzer {
    private var history = mutableListOf<RoadState>()

    @Synchronized
    fun analyze(frame: ByteArray): RoadIntelligenceResult {
        val bitmap = try {
            BitmapFactory.decodeByteArray(frame, 0, frame.size)
        } catch (e: Exception) {
            null
        }
        if (bitmap == null) {
            return RoadIntelligenceResult(
                roadState = RoadState.UNKNOWN,
                intersectionType = IntersectionType.NONE,
                pathSafety = PathSafety.UNKNOWN,
                confidence = 0f
            )
        }
        val result = analyzeBitmap(bitmap)
        bitmap.recycle()
        Log.d("RoadTrajectoryAnalyzer", "Analyzed roadState=${result.roadState} confidence=${result.confidence}")
        return result
    }

    @Synchronized
    fun analyzeBitmap(bitmap: Bitmap): RoadIntelligenceResult {
        val width = bitmap.width
        val height = bitmap.height
        val startY = (height * 0.6).toInt()
        val endY = (height * 0.9).toInt()
        val regionHeight = endY - startY
        if (width <= 0 || regionHeight <= 0) {
            return RoadIntelligenceResult(RoadState.UNKNOWN, IntersectionType.NONE, PathSafety.UNKNOWN, 0f)
        }

        val pixels = IntArray(width * regionHeight)
        bitmap.getPixels(pixels, 0, width, 0, startY, width, regionHeight)

        val step = 8
        var leftSum = 0L
        var rightSum = 0L
        var centerSum = 0L
        val leftBoundary = width / 3
        val rightBoundary = 2 * width / 3
        var sampledPixels = 0

        var y = 0
        while (y < regionHeight) {
            val rowOffset = y * width
            var x = 0
            while (x < width) {
                val pixel = pixels[rowOffset + x]
                val r = (pixel shr 16) and 0xFF
                val g = (pixel shr 8) and 0xFF
                val b = pixel and 0xFF
                val intensity = (r + g + b) / 3
                when {
                    x < leftBoundary -> leftSum += intensity
                    x > rightBoundary -> rightSum += intensity
                    else -> centerSum += intensity
                }
                sampledPixels++
                x += step
            }
            y += step
        }

        val pixelsPerSection = if (sampledPixels > 0) sampledPixels / 3 else 1
        val avgLeft = leftSum.toFloat() / pixelsPerSection
        val avgRight = rightSum.toFloat() / pixelsPerSection
        val avgCenter = centerSum.toFloat() / pixelsPerSection
        val diffLeft = avgLeft - avgCenter
        val diffRight = avgRight - avgCenter
        val diffCenter = avgCenter - (avgLeft + avgRight) / 2f
        val roadState = when {
            diffLeft > 20f && diffLeft > diffRight + 10f -> RoadState.CURVE_LEFT
            diffRight > 20f && diffRight > diffLeft + 10f -> RoadState.CURVE_RIGHT
            diffCenter > 35f -> RoadState.STRAIGHT
            else -> RoadState.UNKNOWN
        }
        history.add(roadState)
        if (history.size > 10) history.removeAt(0)
        val counts = history.groupBy { it }.mapValues { it.value.size }
        val smoothedState = counts.maxByOrNull { it.value }?.key ?: RoadState.UNKNOWN
        val agreement = counts[smoothedState]?.toFloat() ?: 0f
        val confidence = agreement / history.size
        val finalState = if (confidence >= 0.6f) smoothedState else RoadState.UNKNOWN
        val initialSafety = when (finalState) {
            RoadState.STRAIGHT -> PathSafety.SAFE
            RoadState.CURVE_LEFT, RoadState.CURVE_RIGHT -> PathSafety.CAUTION
            RoadState.UNKNOWN -> PathSafety.UNKNOWN
        }
        return RoadIntelligenceResult(
            roadState = finalState,
            intersectionType = IntersectionType.NONE,
            pathSafety = initialSafety,
            confidence = confidence
        )
    }
}
