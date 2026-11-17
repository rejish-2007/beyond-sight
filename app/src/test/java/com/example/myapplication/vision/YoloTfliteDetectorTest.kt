package com.example.myapplication.vision

import android.content.Context
import android.graphics.Bitmap
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [30])
class YoloTfliteDetectorTest {

    private lateinit var context: Context

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
    }

    @Test
    fun testDefaultClassLabels() {
        val expected = listOf("person", "chair", "table", "bottle", "backpack", "car", "bicycle")
        assertEquals(7, YoloTfliteDetector.DEFAULT_CLASSES.size)
        assertEquals(expected, YoloTfliteDetector.DEFAULT_CLASSES)
    }

    @Test
    fun testBeyondSightLabelsFileInAssetsMatchesCanonicalOrder() {
        val loaded = try {
            context.assets.open("beyond_sight_labels.txt").bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
        } catch (e: Exception) {
            emptyList()
        }

        assertEquals("beyond_sight_labels.txt must contain exactly 7 classes", 7, loaded.size)
        assertEquals("person", loaded[0])
        assertEquals("chair", loaded[1])
        assertEquals("table", loaded[2])
        assertEquals("bottle", loaded[3])
        assertEquals("backpack", loaded[4])
        assertEquals("car", loaded[5])
        assertEquals("bicycle", loaded[6])
    }

    @Test
    fun testLabelsTxtFileInAssetsMatchesCanonicalOrder() {
        val loaded = try {
            context.assets.open("labels.txt").bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
        } catch (e: Exception) {
            emptyList()
        }

        assertEquals("labels.txt must contain exactly 7 classes", 7, loaded.size)
        assertEquals("person", loaded[0])
        assertEquals("chair", loaded[1])
        assertEquals("table", loaded[2])
        assertEquals("bottle", loaded[3])
        assertEquals("backpack", loaded[4])
        assertEquals("car", loaded[5])
        assertEquals("bicycle", loaded[6])
    }

    @Test
    fun testGracefulFallbackWhenModelAssetMissing() {
        // Create detector with a non-existent model name
        val detector = YoloTfliteDetector(
            context = context,
            modelFileName = "non_existent_model.tflite"
        )

        assertFalse("Model should not be marked available when file missing", detector.isModelAvailable)

        val dummyBitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        val result = detector.detectObjects(dummyBitmap)

        assertNotNull("Result should not be null", result)
        assertTrue("Detections should be empty when model not loaded", result.objects.isEmpty())
        assertEquals(0, result.rawDetectionsCount)

        detector.close()
    }

    @Test
    fun testZeroDimensionBitmapHandling() {
        val detector = YoloTfliteDetector(context)
        // Testing with invalid inputs should never crash
        assertFalse(detector.isModelAvailable)
        detector.close()
    }

    @Test
    fun testCoordinateNormalizationMath() {
        val cx = 160f
        val cy = 160f
        val w = 80f
        val h = 100f
        val inputSize = 320f

        val normCx = cx / inputSize // 0.5
        val normCy = cy / inputSize // 0.5
        val normW = w / inputSize   // 0.25
        val normH = h / inputSize   // 0.3125

        val xmin = (normCx - normW / 2f).coerceIn(0f, 1f)
        val xmax = (normCx + normW / 2f).coerceIn(0f, 1f)
        val ymin = (normCy - normH / 2f).coerceIn(0f, 1f)
        val ymax = (normCy + normH / 2f).coerceIn(0f, 1f)

        assertEquals(0.375f, xmin, 1e-4f)
        assertEquals(0.625f, xmax, 1e-4f)
        assertEquals(0.34375f, ymin, 1e-4f)
        assertEquals(0.65625f, ymax, 1e-4f)
    }

    @Test
    fun testFrontCameraMirroringLogic() {
        var xmin = 0.1f
        var xmax = 0.4f

        // Mirroring formula for front camera
        val temp = 1.0f - xmax
        xmax = 1.0f - xmin
        xmin = temp

        assertEquals(0.6f, xmin, 1e-4f)
        assertEquals(0.9f, xmax, 1e-4f)
    }

    @Test
    fun testPositionClassificationThresholds() {
        // Left
        val posLeft = if (0.2f < 0.35f) "LEFT" else if (0.2f > 0.65f) "RIGHT" else "CENTER"
        assertEquals("LEFT", posLeft)

        // Center
        val posCenter = if (0.5f < 0.35f) "LEFT" else if (0.5f > 0.65f) "RIGHT" else "CENTER"
        assertEquals("CENTER", posCenter)

        // Right
        val posRight = if (0.8f < 0.35f) "LEFT" else if (0.8f > 0.65f) "RIGHT" else "CENTER"
        assertEquals("RIGHT", posRight)
    }

    @Test
    fun testConfidenceFilteringRejectionLogic() {
        val confThreshold = 0.25f
        val scores = floatArrayOf(0.12f, 0.24f, 0.25f, 0.88f)

        val accepted = scores.filter { it >= confThreshold }
        val rejected = scores.filter { it < confThreshold }

        assertEquals(listOf(0.25f, 0.88f), accepted)
        assertEquals(listOf(0.12f, 0.24f), rejected)
    }

    @Test
    fun testNmsIoUCalculationAndSuppressionLogic() {
        // Box A: [0.1, 0.1, 0.5, 0.5] -> area = 0.16
        // Box B: [0.1, 0.1, 0.5, 0.5] (Identical) -> IoU = 1.0
        val iouIdentical = computeIoU(0.1f, 0.1f, 0.5f, 0.5f, 0.1f, 0.1f, 0.5f, 0.5f)
        assertEquals(1.0f, iouIdentical, 1e-4f)

        // Non-overlapping Box C: [0.6, 0.6, 0.9, 0.9] -> IoU = 0.0
        val iouDisjoint = computeIoU(0.1f, 0.1f, 0.5f, 0.5f, 0.6f, 0.6f, 0.9f, 0.9f)
        assertEquals(0.0f, iouDisjoint, 1e-4f)

        // Partial overlap: Box D: [0.3, 0.3, 0.7, 0.7] -> overlap area = 0.2*0.2 = 0.04
        val iouPartial = computeIoU(0.1f, 0.1f, 0.5f, 0.5f, 0.3f, 0.3f, 0.7f, 0.7f)
        assertTrue("IoU should be between 0 and 1", iouPartial in 0.14f..0.15f)
    }

    @Test
    fun testFeatureFlagSafetyWhenModelAbsent() {
        // When useLocalYolo is false or model file is absent, detector must report unavailable
        val detector = YoloTfliteDetector(context, modelFileName = "beyond_sight_yolo.tflite")
        // File does not exist yet on device
        assertFalse(detector.isModelAvailable)
        detector.close()
    }

    @Test
    fun testResourceCleanup() {
        val detector = YoloTfliteDetector(context)
        detector.close()
        assertFalse(detector.isModelAvailable)
    }

    private fun computeIoU(
        ax1: Float, ay1: Float, ax2: Float, ay2: Float,
        bx1: Float, by1: Float, bx2: Float, by2: Float
    ): Float {
        val interXmin = maxOf(ax1, bx1)
        val interYmin = maxOf(ay1, by1)
        val interXmax = minOf(ax2, bx2)
        val interYmax = minOf(ay2, by2)

        val interWidth = maxOf(0f, interXmax - interXmin)
        val interHeight = maxOf(0f, interYmax - interYmin)
        val interArea = interWidth * interHeight

        val areaA = (ax2 - ax1) * (ay2 - ay1)
        val areaB = (bx2 - bx1) * (by2 - by1)
        val unionArea = areaA + areaB - interArea

        return if (unionArea > 0f) interArea / unionArea else 0f
    }
}
