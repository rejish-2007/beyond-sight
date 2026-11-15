package com.example.myapplication.processor

import android.graphics.Bitmap
import android.graphics.Color
import com.example.myapplication.model.CorridorState
import com.example.myapplication.model.DepthAvailability
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.DirectionChoice
import com.example.myapplication.model.ExposureCondition
import com.example.myapplication.model.PathSystemState
import com.example.myapplication.model.QualityStatus
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.VerticalTransitionType
import com.example.myapplication.model.VisionAnalysisResult
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [30])
class ComprehensivePathAnalysisTest {

    private lateinit var qualityAnalyzer: ImageQualityAnalyzer
    private lateinit var walkableAnalyzer: WalkableRegionAnalyzer
    private lateinit var verticalAnalyzer: VerticalTransitionAnalyzer
    private lateinit var junctionClassifier: JunctionClassifier
    private lateinit var ttsFormatter: PathAnalysisTtsFormatter
    private lateinit var manager: ComprehensivePathAnalysisManager

    @Before
    fun setUp() {
        qualityAnalyzer = ImageQualityAnalyzer()
        walkableAnalyzer = WalkableRegionAnalyzer()
        verticalAnalyzer = VerticalTransitionAnalyzer()
        junctionClassifier = JunctionClassifier()
        ttsFormatter = PathAnalysisTtsFormatter()
        manager = ComprehensivePathAnalysisManager(
            qualityAnalyzer,
            walkableAnalyzer,
            verticalAnalyzer,
            junctionClassifier,
            ttsFormatter
        )
    }

    @Test
    fun testImageQualityStaleTimestamp() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        val oldTimestamp = System.currentTimeMillis() - 2500L // 2.5 seconds old
        val quality = qualityAnalyzer.analyze(bitmap, oldTimestamp)

        assertTrue("Old frame must be marked stale", quality.isStale)
        assertEquals("Stale frame status must be UNUSABLE", QualityStatus.UNUSABLE, quality.status)
        bitmap.recycle()
    }

    @Test
    fun testImageQualityLowLight() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        // Black bitmap -> low light
        for (y in 0 until 100) {
            for (x in 0 until 100) {
                bitmap.setPixel(x, y, Color.BLACK)
            }
        }
        val quality = qualityAnalyzer.analyze(bitmap, System.currentTimeMillis())

        assertEquals(ExposureCondition.LOW_LIGHT, quality.exposureCondition)
        assertEquals(QualityStatus.UNUSABLE, quality.status) // also uniform/obstructed
        bitmap.recycle()
    }

    @Test
    fun testWalkableRegionNoObstacles() {
        val info = walkableAnalyzer.analyze(null, emptyList())

        assertEquals(RegionStatus.OPEN, info.leftRegion)
        assertEquals(RegionStatus.OPEN, info.centerRegion)
        assertEquals(RegionStatus.OPEN, info.rightRegion)
        assertEquals(CorridorState.WIDE, info.corridorState)
    }

    @Test
    fun testWalkableRegionCenterBlockedObstacle() {
        val centerObstacle = DetectedObject(
            `object` = "chair",
            confidence = 0.88f,
            position = "CENTER",
            boundingBox = listOf(0.5f, 0.4f, 0.85f, 0.6f) // ymin, xmin, ymax, xmax
        )

        val info = walkableAnalyzer.analyze(null, listOf(centerObstacle))

        assertEquals(RegionStatus.OPEN, info.leftRegion)
        assertEquals(RegionStatus.BLOCKED, info.centerRegion)
        assertEquals(RegionStatus.OPEN, info.rightRegion)
        assertEquals(CorridorState.RESTRICTED, info.corridorState)
    }

    @Test
    fun testWalkableRegionAllLanesBlocked() {
        val leftObj = DetectedObject(
            `object` = "box",
            confidence = 0.9f,
            boundingBox = listOf(0.5f, 0.05f, 0.85f, 0.28f)
        )
        val centerObj = DetectedObject(
            `object` = "person",
            confidence = 0.95f,
            boundingBox = listOf(0.4f, 0.38f, 0.9f, 0.62f)
        )
        val rightObj = DetectedObject(
            `object` = "trash can",
            confidence = 0.85f,
            boundingBox = listOf(0.55f, 0.72f, 0.88f, 0.95f)
        )

        val info = walkableAnalyzer.analyze(null, listOf(leftObj, centerObj, rightObj))

        assertEquals(RegionStatus.BLOCKED, info.leftRegion)
        assertEquals(RegionStatus.BLOCKED, info.centerRegion)
        assertEquals(RegionStatus.BLOCKED, info.rightRegion)
        assertEquals(CorridorState.BLOCKED, info.corridorState)
    }

    @Test
    fun testVerticalTransitionDescendingStairsCaution() {
        val transitions = verticalAnalyzer.analyze(
            bitmap = null,
            geminiHazards = listOf("flight of stairs down ahead"),
            geminiScene = "A dark stairwell descending to lower level"
        )

        assertTrue(transitions.isNotEmpty())
        val stairs = transitions.first()
        assertEquals(VerticalTransitionType.STAIRS_DOWN, stairs.type)
        assertTrue("Descending stairs MUST require immediate caution", stairs.requiresImmediateCaution)
    }

    @Test
    fun testVerticalTransitionDropOffCaution() {
        val transitions = verticalAnalyzer.analyze(
            bitmap = null,
            geminiHazards = listOf("platform edge drop"),
            geminiScene = "Subway platform edge with drop to tracks"
        )

        assertTrue(transitions.isNotEmpty())
        val drop = transitions.first()
        assertEquals(VerticalTransitionType.DROP_OFF_SUSPECTED, drop.type)
        assertTrue("Drop off MUST require immediate caution", drop.requiresImmediateCaution)
    }

    @Test
    fun testCandidateDirectionsCriticalHazardForcesStop() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        // Draw non-uniform content so quality analyzer passes
        for (y in 0 until 100) {
            for (x in 0 until 100) {
                bitmap.setPixel(x, y, if ((x / 10 + y / 10) % 2 == 0) Color.rgb(180, 180, 180) else Color.rgb(100, 100, 100))
            }
        }

        val geminiHazard = VisionAnalysisResult(
            scene = "Walkway leading to a steep drop",
            hazards = listOf("steep ledge drop")
        )

        val result = manager.analyze(bitmap, emptyList(), geminiResult = geminiHazard)

        assertEquals(1, result.candidateDirections.size)
        assertEquals(DirectionChoice.STOP_AND_VERIFY, result.candidateDirections.first().direction)
        assertEquals(PathSystemState.POTENTIAL_HAZARD_DETECTED, result.systemHealth.state)
        bitmap.recycle()
    }

    @Test
    fun testCandidateDirectionsCenterBlockedSuggestsSides() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        for (y in 0 until 100) {
            for (x in 0 until 100) {
                bitmap.setPixel(x, y, if ((x / 10 + y / 10) % 2 == 0) Color.rgb(180, 180, 180) else Color.rgb(100, 100, 100))
            }
        }

        val centerObstacle = DetectedObject(
            `object` = "barrier",
            confidence = 0.9f,
            boundingBox = listOf(0.4f, 0.35f, 0.85f, 0.65f)
        )

        val result = manager.analyze(bitmap, listOf(centerObstacle))

        val directions = result.candidateDirections.map { it.direction }
        assertFalse("STRAIGHT must not be candidate when center blocked", directions.contains(DirectionChoice.STRAIGHT))
        assertTrue("LEFT or RIGHT must be suggested", directions.contains(DirectionChoice.LEFT) || directions.contains(DirectionChoice.RIGHT))
        bitmap.recycle()
    }

    @Test
    fun testDepthStatusExplicitlyUnavailable() {
        val result = manager.analyze(null, emptyList())

        assertEquals(DepthAvailability.UNAVAILABLE, result.depthStatus.mode)
        assertTrue(result.depthStatus.note.contains("DISTANCE_STATUS = UNAVAILABLE"))
    }

    @Test
    fun testTtsFormatterNoGuaranteedSafeClaims() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        for (y in 0 until 100) {
            for (x in 0 until 100) {
                bitmap.setPixel(x, y, if ((x / 10 + y / 10) % 2 == 0) Color.rgb(180, 180, 180) else Color.rgb(100, 100, 100))
            }
        }

        val result = manager.analyze(bitmap, emptyList())

        assertNotNull(result.spokenAdvice)
        val spoken = result.spokenAdvice!!.lowercase()

        // Verify conservative phrasing: Must NEVER claim guaranteed physical safety
        assertFalse("Advice must never claim 'safe to walk'", spoken.contains("safe to walk"))
        assertFalse("Advice must never claim 'clear to go'", spoken.contains("clear to go"))
        assertFalse("Advice must never claim 'guaranteed safe'", spoken.contains("guaranteed"))

        bitmap.recycle()
    }

    @Test
    fun testEndToEndManagerIntegration() {
        val bitmap = Bitmap.createBitmap(100, 100, Bitmap.Config.ARGB_8888)
        for (y in 0 until 100) {
            for (x in 0 until 100) {
                bitmap.setPixel(x, y, if ((x / 10 + y / 10) % 2 == 0) Color.rgb(150, 150, 150) else Color.rgb(90, 90, 90))
            }
        }

        val result = manager.analyze(
            bitmap = bitmap,
            detectedObjects = emptyList(),
            frameTimestampMs = System.currentTimeMillis()
        )

        assertEquals(DepthAvailability.UNAVAILABLE, result.depthStatus.mode)
        assertEquals(RegionStatus.OPEN, result.walkableRegions.centerRegion)
        assertEquals(DirectionChoice.STRAIGHT, result.candidateDirections.first().direction)
        assertEquals(PathSystemState.OBSERVATION_AVAILABLE, result.systemHealth.state)
        assertNotNull(result.spokenAdvice)

        bitmap.recycle()
    }
}
