package com.example.myapplication.processor

import android.graphics.Bitmap
import com.example.myapplication.model.HazardLocation
import com.example.myapplication.model.VerticalTransition
import com.example.myapplication.model.VerticalTransitionType
import kotlin.math.abs

class VerticalTransitionAnalyzer {

    companion object {
        private const val HORIZONTAL_EDGE_RATIO_STAIRS = 1.7f
    }

    fun analyze(
        bitmap: Bitmap?,
        geminiHazards: List<String> = emptyList(),
        geminiScene: String = ""
    ): List<VerticalTransition> {
        val transitions = mutableListOf<VerticalTransition>()

        // 1. Check AI scene & hazard keywords (high semantic precision)
        val combinedText = (geminiHazards.joinToString(" ") + " " + geminiScene).lowercase()

        when {
            combinedText.contains("stairs down") || combinedText.contains("staircase down") ||
                    combinedText.contains("flight of stairs down") || combinedText.contains("descending stairs") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.STAIRS_DOWN,
                        confidence = 0.90f,
                        location = HazardLocation.CENTER,
                        requiresImmediateCaution = true,
                        details = "Descending stairs identified in scene. Extreme fall hazard."
                    )
                )
            }
            combinedText.contains("drop") || combinedText.contains("ledge") ||
                    combinedText.contains("platform edge") || combinedText.contains("cliff") || combinedText.contains("hole") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.DROP_OFF_SUSPECTED,
                        confidence = 0.88f,
                        location = HazardLocation.FULL_WIDTH,
                        requiresImmediateCaution = true,
                        details = "Potential drop-off or ledge identified. Stop and verify path."
                    )
                )
            }
            combinedText.contains("stairs up") || combinedText.contains("staircase up") ||
                    combinedText.contains("ascending stairs") || combinedText.contains("flight of stairs up") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.STAIRS_UP,
                        confidence = 0.88f,
                        location = HazardLocation.CENTER,
                        requiresImmediateCaution = false,
                        details = "Ascending stairs identified ahead."
                    )
                )
            }
            combinedText.contains("ramp up") || combinedText.contains("incline") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.RAMP_UP,
                        confidence = 0.80f,
                        location = HazardLocation.CENTER,
                        requiresImmediateCaution = false,
                        details = "Upward ramp/incline identified."
                    )
                )
            }
            combinedText.contains("ramp down") || combinedText.contains("decline") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.RAMP_DOWN,
                        confidence = 0.80f,
                        location = HazardLocation.CENTER,
                        requiresImmediateCaution = false,
                        details = "Downward ramp/slope identified."
                    )
                )
            }
            combinedText.contains("kerb") || combinedText.contains("curb") ||
                    combinedText.contains("single step") || combinedText.contains("threshold") -> {
                transitions.add(
                    VerticalTransition(
                        type = VerticalTransitionType.KERB_OR_STEP,
                        confidence = 0.82f,
                        location = HazardLocation.CENTER,
                        requiresImmediateCaution = true,
                        details = "Step or kerb edge identified across path."
                    )
                )
            }
        }

        // 2. Visual edge feature analysis on lower half of image
        if (bitmap != null && !bitmap.isRecycled && bitmap.width > 30 && bitmap.height > 30) {
            val visualTransition = analyzeVisualEdges(bitmap)
            if (visualTransition != null) {
                // If not already detected with higher priority, add visual transition
                val alreadyPresent = transitions.any { it.type == visualTransition.type }
                if (!alreadyPresent) {
                    transitions.add(visualTransition)
                }
            }
        }

        return transitions
    }

    private fun analyzeVisualEdges(bitmap: Bitmap): VerticalTransition? {
        val w = bitmap.width
        val h = bitmap.height
        val startY = (h * 0.50f).toInt()
        val endY = (h * 0.90f).toInt()
        val step = 4

        var horizontalEdgeEnergy = 0.0
        var verticalEdgeEnergy = 0.0
        var count = 0

        var topHalfLumaSum = 0.0
        var topHalfCount = 0
        var bottomHalfLumaSum = 0.0
        var bottomHalfCount = 0

        val midY = (startY + endY) / 2

        var y = startY + step
        while (y < endY - step) {
            var x = step
            while (x < w - step) {
                val p = bitmap.getPixel(x, y)
                val pUp = bitmap.getPixel(x, y - step)
                val pDown = bitmap.getPixel(x, y + step)
                val pLeft = bitmap.getPixel(x - step, y)
                val pRight = bitmap.getPixel(x + step, y)

                val luma = ((p shr 16 and 0xFF) + (p shr 8 and 0xFF) + (p and 0xFF)) / 3
                val lumaUp = ((pUp shr 16 and 0xFF) + (pUp shr 8 and 0xFF) + (pUp and 0xFF)) / 3
                val lumaDown = ((pDown shr 16 and 0xFF) + (pDown shr 8 and 0xFF) + (pDown and 0xFF)) / 3
                val lumaLeft = ((pLeft shr 16 and 0xFF) + (pLeft shr 8 and 0xFF) + (pLeft and 0xFF)) / 3
                val lumaRight = ((pRight shr 16 and 0xFF) + (pRight shr 8 and 0xFF) + (pRight and 0xFF)) / 3

                val hEdge = abs(lumaDown - lumaUp)
                val vEdge = abs(lumaRight - lumaLeft)

                horizontalEdgeEnergy += hEdge
                verticalEdgeEnergy += vEdge
                count++

                if (y < midY) {
                    topHalfLumaSum += luma
                    topHalfCount++
                } else {
                    bottomHalfLumaSum += luma
                    bottomHalfCount++
                }

                x += step
            }
            y += step
        }

        if (count == 0) return null

        val avgHEdge = horizontalEdgeEnergy / count
        val avgVEdge = verticalEdgeEnergy / count
        val edgeRatio = if (avgVEdge > 0.1) avgHEdge / avgVEdge else 1.0

        val topLuma = if (topHalfCount > 0) topHalfLumaSum / topHalfCount else 128.0
        val bottomLuma = if (bottomHalfCount > 0) bottomHalfLumaSum / bottomHalfCount else 128.0

        // Strong periodic horizontal edge patterns indicate stairs or steps
        if (edgeRatio > HORIZONTAL_EDGE_RATIO_STAIRS && avgHEdge > 18.0) {
            // If bottom region is substantially darker than top region, shadows indicate downward stairs / void
            return if (topLuma - bottomLuma > 25.0) {
                VerticalTransition(
                    type = VerticalTransitionType.STAIRS_DOWN,
                    confidence = 0.72f,
                    location = HazardLocation.CENTER,
                    requiresImmediateCaution = true,
                    details = "Repetitive horizontal edge shadows suggest descending stairs."
                )
            } else {
                VerticalTransition(
                    type = VerticalTransitionType.STAIRS_UP,
                    confidence = 0.70f,
                    location = HazardLocation.CENTER,
                    requiresImmediateCaution = false,
                    details = "Repetitive horizontal edges suggest ascending steps."
                )
            }
        }

        // Drop-off detection: Sudden dark abyss at bottom of corridor
        if (bottomLuma < 25.0 && topLuma > 70.0 && avgHEdge > 25.0) {
            return VerticalTransition(
                type = VerticalTransitionType.DROP_OFF_SUSPECTED,
                confidence = 0.68f,
                location = HazardLocation.FULL_WIDTH,
                requiresImmediateCaution = true,
                details = "Sudden dark drop and contrast edge ahead."
            )
        }

        return null
    }
}
