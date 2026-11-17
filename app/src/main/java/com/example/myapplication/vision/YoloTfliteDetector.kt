package com.example.myapplication.vision

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.example.myapplication.model.DetectedObject
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * YoloTfliteDetector
 * -------------------
 * On-device local object detector utilizing TensorFlow Lite for lightweight YOLO11n models.
 * Operates completely offline, returns structured detections with canonical class names,
 * and falls back safely if the model asset is unavailable or inference fails.
 */
class YoloTfliteDetector(
    private val context: Context,
    val modelFileName: String = "beyond_sight_yolo.tflite",
    val labelsFileName: String = "labels.txt",
    val inputSize: Int = 640,
    var confThreshold: Float = 0.25f,
    var iouThreshold: Float = 0.45f
) : AutoCloseable {

    companion object {
        private const val TAG = "YoloTfliteDetector"
        val DEFAULT_CLASSES = listOf(
            "person", "chair", "table", "bottle", "backpack", "car", "bicycle"
        )
    }

    var isModelAvailable: Boolean = false
        private set

    private var interpreter: Interpreter? = null
    private var labels: List<String> = DEFAULT_CLASSES
    private var isNchw: Boolean = true
    private var numClasses: Int = 7
    private var numAnchors: Int = 2100

    var modelInputWidth: Int = inputSize
        private set
    var modelInputHeight: Int = inputSize
        private set

    init {
        loadLabels()
        loadModel()
    }

    private fun loadLabels() {
        val candidateFiles = listOf(labelsFileName, "labels.txt", "beyond_sight_labels.txt")
        for (candidate in candidateFiles) {
            try {
                context.assets.open(candidate).bufferedReader().useLines { lines ->
                    val loaded = lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
                    if (loaded.isNotEmpty()) {
                        labels = loaded
                        numClasses = labels.size
                        Log.i(TAG, "Loaded ${labels.size} labels from $candidate")
                        return
                    }
                }
            } catch (e: Exception) {
                // Try next candidate
            }
        }
        Log.w(TAG, "Could not load labels from assets; using default 7 classes.")
        labels = DEFAULT_CLASSES
        numClasses = labels.size
    }

    private fun loadModel() {
        try {
            val assetFileDescriptor = context.assets.openFd(modelFileName)
            val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
            val fileChannel = inputStream.channel
            val startOffset = assetFileDescriptor.startOffset
            val declaredLength = assetFileDescriptor.declaredLength
            val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)

            val options = Interpreter.Options().apply {
                setNumThreads(4)
            }
            val interp = Interpreter(modelBuffer, options)
            interp.allocateTensors()

            val inTensor = interp.getInputTensor(0)
            val inShape = inTensor.shape()
            // Check NCHW [1, 3, H, W] vs NHWC [1, H, W, 3]
            isNchw = inShape.size == 4 && inShape[1] == 3
            if (inShape.size == 4) {
                if (isNchw) {
                    modelInputHeight = inShape[2]
                    modelInputWidth = inShape[3]
                } else {
                    modelInputHeight = inShape[1]
                    modelInputWidth = inShape[2]
                }
            }

            val outTensor = interp.getOutputTensor(0)
            val outShape = outTensor.shape()
            if (outShape.size == 3) {
                if (outShape[1] == 4 + numClasses) {
                    numAnchors = outShape[2]
                } else if (outShape[2] == 4 + numClasses) {
                    numAnchors = outShape[1]
                }
            }

            interpreter = interp
            isModelAvailable = true
            Log.i(TAG, "Successfully loaded $modelFileName (inputShape=${inShape.contentToString()}, isNchw=$isNchw, anchors=$numAnchors, resolution=${modelInputWidth}x${modelInputHeight})")
        } catch (e: IOException) {
            isModelAvailable = false
            Log.w(TAG, "Model file '$modelFileName' not found in assets. YoloTfliteDetector disabled until model is placed in assets/.")
        } catch (e: Exception) {
            isModelAvailable = false
            Log.e(TAG, "Error initializing TFLite interpreter for '$modelFileName': ${e.message}", e)
        }
    }

    /**
     * Run inference on a camera frame bitmap.
     * Returns a LocalDetectionResult with source = "YOLO_TFLITE".
     *
     * ASSISTIVE SAFETY NOTICE: Object detection identifies discrete visual targets and does
     * NOT constitute terrain clearance analysis or free-space path verification. A frame with
     * zero detections must never be interpreted as an unobstructed walking path.
     * Thread-safe: synchronized to prevent concurrent access to the non-thread-safe TFLite interpreter.
     */
    @Synchronized
    fun detectObjects(bitmap: Bitmap, isFrontCamera: Boolean = false): LocalDetectionResult {
        val startTime = System.currentTimeMillis()
        val interp = interpreter

        if (!isModelAvailable || interp == null || bitmap.width <= 0 || bitmap.height <= 0) {
            return LocalDetectionResult(
                objects = emptyList(),
                latencyMs = System.currentTimeMillis() - startTime,
                rawDetectionsCount = 0,
                afterConfidenceFilterCount = 0,
                afterCoordinateTransformCount = 0
            )
        }

        try {
            // 1. Preprocessing: Resize & Normalize to float32 [0.0f, 1.0f]
            val effWidth = if (modelInputWidth > 0) modelInputWidth else inputSize
            val effHeight = if (modelInputHeight > 0) modelInputHeight else inputSize
            val resized = Bitmap.createScaledBitmap(bitmap, effWidth, effHeight, true)
            val inputBuffer = preprocessBitmap(resized, effWidth, effHeight, isNchw)
            if (resized != bitmap) {
                resized.recycle()
            }

            // 2. Output buffer allocation
            // Ultralytics YOLO output is [1, 4 + numClasses, numAnchors]
            val outputArray = Array(1) { Array(4 + numClasses) { FloatArray(numAnchors) } }

            // 3. Inference
            interp.run(inputBuffer, outputArray)

            // 4. Output tensor decoding & confidence filtering
            val rawBoxes = outputArray[0]
            val candidates = mutableListOf<RawCandidate>()
            var rawDetections = 0

            for (a in 0 until numAnchors) {
                // Find class with highest score
                var bestConf = 0f
                var bestCls = -1
                for (c in 0 until numClasses) {
                    val score = rawBoxes[4 + c][a]
                    if (score > bestConf) {
                        bestConf = score
                        bestCls = c
                    }
                }

                if (bestConf > 0.05f) {
                    rawDetections++
                }

                if (bestConf >= confThreshold && bestCls >= 0) {
                    var cx = rawBoxes[0][a]
                    var cy = rawBoxes[1][a]
                    var w = rawBoxes[2][a]
                    var h = rawBoxes[3][a]

                    // If coordinates are in pixels [0, effWidth/Height], normalize to [0, 1]
                    if (cx > 1.0f || w > 1.0f || cy > 1.0f || h > 1.0f) {
                        cx /= effWidth
                        cy /= effHeight
                        w /= effWidth
                        h /= effHeight
                    }

                    var xmin = (cx - w / 2f).coerceIn(0f, 1f)
                    var ymin = (cy - h / 2f).coerceIn(0f, 1f)
                    var xmax = (cx + w / 2f).coerceIn(0f, 1f)
                    var ymax = (cy + h / 2f).coerceIn(0f, 1f)

                    if (isFrontCamera) {
                        val temp = 1.0f - xmax
                        xmax = 1.0f - xmin
                        xmin = temp
                    }

                    candidates.add(
                        RawCandidate(
                            classId = bestCls,
                            label = labels.getOrElse(bestCls) { "object" },
                            confidence = bestConf,
                            ymin = ymin,
                            xmin = xmin,
                            ymax = ymax,
                            xmax = xmax
                        )
                    )
                }
            }

            val afterConfCount = candidates.size

            // 5. Non-Maximum Suppression (NMS)
            val nmsFiltered = applyNms(candidates, iouThreshold)

            // 6. Map to DetectedObject models
            val detectedObjects = nmsFiltered.map { cand ->
                val posX = (cand.xmin + cand.xmax) / 2f
                val positionLabel = when {
                    posX < 0.35f -> "LEFT"
                    posX > 0.65f -> "RIGHT"
                    else -> "CENTER"
                }

                DetectedObject(
                    trackingId = null,
                    `object` = cand.label,
                    label = cand.label,
                    confidence = cand.confidence,
                    position = positionLabel,
                    moving = false,
                    pathRisk = if (positionLabel == "CENTER") "HIGH" else "SAFE",
                    boundingBox = listOf(cand.ymin, cand.xmin, cand.ymax, cand.xmax),
                    source = "YOLO_TFLITE"
                )
            }

            val latency = System.currentTimeMillis() - startTime
            Log.d(TAG, "YOLO inference complete: raw=$rawDetections confFiltered=$afterConfCount nms=${detectedObjects.size} latency=${latency}ms")

            return LocalDetectionResult(
                objects = detectedObjects,
                latencyMs = latency,
                rawDetectionsCount = rawDetections,
                afterConfidenceFilterCount = afterConfCount,
                afterCoordinateTransformCount = detectedObjects.size
            )

        } catch (e: Exception) {
            Log.e(TAG, "Error during YOLO TFLite inference: ${e.message}", e)
            return LocalDetectionResult(
                objects = emptyList(),
                latencyMs = System.currentTimeMillis() - startTime,
                rawDetectionsCount = 0,
                afterConfidenceFilterCount = 0,
                afterCoordinateTransformCount = 0
            )
        }
    }

    private fun preprocessBitmap(bitmap: Bitmap, width: Int, height: Int, nchw: Boolean): ByteBuffer {
        val bytesPerChannel = 4 // float32
        val buffer = ByteBuffer.allocateDirect(1 * 3 * width * height * bytesPerChannel).apply {
            order(ByteOrder.nativeOrder())
        }

        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)

        if (nchw) {
            // Planar format [1, 3, H, W]
            val totalPixels = width * height
            // Channel R
            for (i in 0 until totalPixels) {
                val p = pixels[i]
                buffer.putFloat(((p shr 16) and 0xFF) / 255.0f)
            }
            // Channel G
            for (i in 0 until totalPixels) {
                val p = pixels[i]
                buffer.putFloat(((p shr 8) and 0xFF) / 255.0f)
            }
            // Channel B
            for (i in 0 until totalPixels) {
                val p = pixels[i]
                buffer.putFloat((p and 0xFF) / 255.0f)
            }
        } else {
            // Interleaved format [1, H, W, 3]
            for (p in pixels) {
                buffer.putFloat(((p shr 16) and 0xFF) / 255.0f)
                buffer.putFloat(((p shr 8) and 0xFF) / 255.0f)
                buffer.putFloat((p and 0xFF) / 255.0f)
            }
        }

        buffer.rewind()
        return buffer
    }

    private data class RawCandidate(
        val classId: Int,
        val label: String,
        val confidence: Float,
        val ymin: Float,
        val xmin: Float,
        val ymax: Float,
        val xmax: Float
    )

    private fun applyNms(candidates: List<RawCandidate>, iouThresh: Float): List<RawCandidate> {
        val sorted = candidates.sortedByDescending { it.confidence }
        val selected = mutableListOf<RawCandidate>()

        for (cand in sorted) {
            var shouldKeep = true
            for (sel in selected) {
                // Class-specific NMS
                if (cand.classId == sel.classId) {
                    val iou = calculateIoU(cand, sel)
                    if (iou > iouThresh) {
                        shouldKeep = false
                        break
                    }
                }
            }
            if (shouldKeep) {
                selected.add(cand)
            }
        }
        return selected
    }

    private fun calculateIoU(a: RawCandidate, b: RawCandidate): Float {
        val interXmin = maxOf(a.xmin, b.xmin)
        val interYmin = maxOf(a.ymin, b.ymin)
        val interXmax = minOf(a.xmax, b.xmax)
        val interYmax = minOf(a.ymax, b.ymax)

        val interWidth = maxOf(0f, interXmax - interXmin)
        val interHeight = maxOf(0f, interYmax - interYmin)
        val interArea = interWidth * interHeight

        val areaA = (a.xmax - a.xmin) * (a.ymax - a.ymin)
        val areaB = (b.xmax - b.xmin) * (b.ymax - b.ymin)
        val unionArea = areaA + areaB - interArea

        return if (unionArea > 0f) interArea / unionArea else 0f
    }

    @Synchronized
    override fun close() {
        try {
            interpreter?.close()
        } catch (e: Exception) {
            Log.w(TAG, "Error closing TFLite interpreter: ${e.message}")
        } finally {
            interpreter = null
            isModelAvailable = false
        }
    }
}
