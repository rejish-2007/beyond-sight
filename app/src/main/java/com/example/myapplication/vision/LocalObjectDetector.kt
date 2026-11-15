package com.example.myapplication.vision

import android.graphics.Bitmap
import android.util.Log
import com.example.myapplication.model.DetectedObject
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import java.util.concurrent.TimeUnit

data class LocalDetectionResult(
    val objects: List<DetectedObject>,
    val latencyMs: Long,
    val rawDetectionsCount: Int,
    val afterConfidenceFilterCount: Int,
    val afterCoordinateTransformCount: Int,
    val timestampMs: Long = System.currentTimeMillis()
)

class LocalObjectDetector {
    private val TAG = "LocalObjectDetector"

    private val detectorOptions = ObjectDetectorOptions.Builder()
        .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
        .enableMultipleObjects()
        .enableClassification()
        .build()

    private val mlKitDetector = ObjectDetection.getClient(detectorOptions)

    fun detectObjects(bitmap: Bitmap, rotationDegrees: Int = 0, isFrontCamera: Boolean = false): LocalDetectionResult {
        val startTime = System.currentTimeMillis()
        val width = bitmap.width
        val height = bitmap.height

        if (width <= 0 || height <= 0) {
            return LocalDetectionResult(emptyList(), 0L, 0, 0, 0)
        }

        try {
            val inputImage = InputImage.fromBitmap(bitmap, rotationDegrees)
            val task = mlKitDetector.process(inputImage)
            val mlKitObjects = Tasks.await(task, 500, TimeUnit.MILLISECONDS)

            val rawCount = mlKitObjects.size
            val detectedList = mutableListOf<DetectedObject>()
            var afterConfCount = 0

            for (mlObj in mlKitObjects) {
                val box = mlObj.boundingBox
                val topLabel = mlObj.labels.maxByOrNull { it.confidence }
                val rawConfidence = topLabel?.confidence ?: 0.6f
                afterConfCount++

                // Stage E: Coordinate Transformation to Normalized [ymin, xmin, ymax, xmax] in range [0, 1]
                var ymin = box.top.toFloat() / height
                var ymax = box.bottom.toFloat() / height
                var xmin = box.left.toFloat() / width
                var xmax = box.right.toFloat() / width

                ymin = ymin.coerceIn(0f, 1f)
                ymax = ymax.coerceIn(0f, 1f)
                xmin = xmin.coerceIn(0f, 1f)
                xmax = xmax.coerceIn(0f, 1f)

                if (isFrontCamera) {
                    val temp = 1.0f - xmax
                    xmax = 1.0f - xmin
                    xmin = temp
                }

                val posX = (xmin + xmax) / 2f
                val positionLabel = when {
                    posX < 0.4f -> "LEFT"
                    posX > 0.6f -> "RIGHT"
                    else -> "CENTER"
                }

                val rawLabelText = topLabel?.text?.trim()
                val labelText = when {
                    rawLabelText.isNullOrBlank() -> "object"
                    rawLabelText.contains("Home good", ignoreCase = true) -> "home item"
                    rawLabelText.contains("Fashion", ignoreCase = true) -> "fashion item"
                    rawLabelText.contains("Food", ignoreCase = true) -> "food item"
                    rawLabelText.contains("Place", ignoreCase = true) -> "structure"
                    rawLabelText.contains("Plant", ignoreCase = true) -> "plant"
                    else -> rawLabelText.lowercase()
                }

                detectedList.add(
                    DetectedObject(
                        trackingId = mlObj.trackingId,
                        `object` = labelText,
                        label = labelText,
                        confidence = rawConfidence,
                        position = positionLabel,
                        moving = false,
                        pathRisk = if (positionLabel == "CENTER") "HIGH" else "SAFE",
                        boundingBox = listOf(ymin, xmin, ymax, xmax),
                        source = "ML_KIT"
                    )
                )
            }

            val latency = System.currentTimeMillis() - startTime
            Log.d(TAG, "[BS][MLKIT] DETECTOR_COMPLETE raw=$rawCount confFiltered=$afterConfCount final=${detectedList.size} latency=${latency}ms")
            return LocalDetectionResult(
                objects = detectedList,
                latencyMs = latency,
                rawDetectionsCount = rawCount,
                afterConfidenceFilterCount = afterConfCount,
                afterCoordinateTransformCount = detectedList.size
            )

        } catch (e: Exception) {
            Log.e(TAG, "[BS][MLKIT] ML Kit object detection error: ${e.message}", e)
            val latency = System.currentTimeMillis() - startTime
            return LocalDetectionResult(emptyList(), latency, 0, 0, 0)
        }
    }
}
