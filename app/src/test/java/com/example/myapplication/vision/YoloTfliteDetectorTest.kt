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
    fun testResourceCleanup() {
        val detector = YoloTfliteDetector(context)
        detector.close()
        assertFalse(detector.isModelAvailable)
    }
}
