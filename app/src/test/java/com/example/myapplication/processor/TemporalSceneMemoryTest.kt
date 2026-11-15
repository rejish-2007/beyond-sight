package com.example.myapplication.processor

import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.PathSafety
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test

class TemporalSceneMemoryTest {

    private lateinit var memory: TemporalSceneMemory

    @Before
    fun setUp() {
        memory = TemporalSceneMemory(maxHistorySize = 5, stateExpiryMs = 4000L, disappearanceConfirmationFrames = 3)
    }

    @Test
    fun `maintains last five valid scene states and bounds history`() {
        val baseTime = 10000L
        for (i in 1..8) {
            val snapshot = SceneSnapshot(
                frameId = i.toLong(),
                timestampMs = baseTime + (i * 200),
                detectedObjects = listOf(DetectedObject(trackingId = i, `object` = "chair", label = "office chair", position = "CENTER"))
            )
            memory.recordAndEvaluate(snapshot)
        }

        // History capacity should be bounded to 5
        assertEquals(5, memory.getHistorySnapshotCount())
        assertEquals(8L, memory.getLatestSnapshot()?.frameId)
    }

    @Test
    fun `detects newly appearing object`() {
        val frame1 = SceneSnapshot(
            frameId = 1L,
            timestampMs = 1000L,
            detectedObjects = listOf(DetectedObject(trackingId = 1, `object` = "table", label = "dining table", position = "CENTER"))
        )
        val report1 = memory.recordAndEvaluate(frame1)
        assertTrue(report1.hasSignificantChange)

        // Frame 2: person appears
        val frame2 = SceneSnapshot(
            frameId = 2L,
            timestampMs = 1300L,
            detectedObjects = listOf(
                DetectedObject(trackingId = 1, `object` = "table", label = "dining table", position = "CENTER"),
                DetectedObject(trackingId = 2, `object` = "person", label = "pedestrian", position = "LEFT")
            )
        )
        val report2 = memory.recordAndEvaluate(frame2)
        assertTrue(report2.hasSignificantChange)
        assertEquals(1, report2.newObjects.size)
        assertEquals("pedestrian", report2.newObjects[0].displayLabel)
        assertNotNull(report2.speechSummary)
        assertTrue(report2.speechSummary!!.contains("pedestrian"))
    }

    @Test
    fun `does not announce disappearance on single missed detection`() {
        val obj = DetectedObject(trackingId = 10, `object` = "bottle", label = "water bottle", position = "RIGHT")
        val frame1 = SceneSnapshot(frameId = 1L, timestampMs = 1000L, detectedObjects = listOf(obj))
        val frame2 = SceneSnapshot(frameId = 2L, timestampMs = 1300L, detectedObjects = listOf(obj))
        memory.recordAndEvaluate(frame1)
        memory.recordAndEvaluate(frame2)

        // Frame 3: Temporary occlusion (object missed for 1 frame)
        val frame3 = SceneSnapshot(frameId = 3L, timestampMs = 1600L, detectedObjects = emptyList())
        val report3 = memory.recordAndEvaluate(frame3)

        // Must NOT confirm disappearance on 1 missed detection
        assertTrue("Disappearance should not be confirmed on 1 missed frame", report3.confirmedDisappearedObjects.isEmpty())

        // Frame 4: Temporary occlusion continues (2 missed frames)
        val frame4 = SceneSnapshot(frameId = 4L, timestampMs = 1900L, detectedObjects = emptyList())
        val report4 = memory.recordAndEvaluate(frame4)
        assertTrue("Disappearance should not be confirmed on 2 missed frames", report4.confirmedDisappearedObjects.isEmpty())

        // Frame 5: Third consecutive missed frame -> Now confirmed disappeared
        val frame5 = SceneSnapshot(frameId = 5L, timestampMs = 2200L, detectedObjects = emptyList())
        val report5 = memory.recordAndEvaluate(frame5)
        assertEquals(1, report5.confirmedDisappearedObjects.size)
        assertEquals("water bottle", report5.confirmedDisappearedObjects[0].displayLabel)
    }

    @Test
    fun `detects significant spatial movement across zones`() {
        val movingObj1 = DetectedObject(trackingId = 5, `object` = "person", label = "approaching person", position = "LEFT")
        memory.recordAndEvaluate(SceneSnapshot(frameId = 1L, timestampMs = 1000L, detectedObjects = listOf(movingObj1)))

        // Same object now detected in CENTER
        val movingObj2 = DetectedObject(trackingId = 5, `object` = "person", label = "approaching person", position = "CENTER")
        val report = memory.recordAndEvaluate(SceneSnapshot(frameId = 2L, timestampMs = 1300L, detectedObjects = listOf(movingObj2)))

        assertTrue(report.hasSignificantChange)
        assertEquals(1, report.movedObjects.size)
        assertEquals("LEFT to CENTER", report.movedObjects[0].second)
    }

    @Test
    fun `controlled 10-frame test guarantees zero duplicate consecutive announcements`() {
        val staticObject = DetectedObject(trackingId = 100, `object` = "chair", label = "office chair", position = "CENTER")

        var totalAnnouncementsCount = 0

        for (i in 1..10) {
            val snapshot = SceneSnapshot(
                frameId = i.toLong(),
                timestampMs = 5000L + (i * 200),
                detectedObjects = listOf(staticObject),
                pathSafety = PathSafety.SAFE
            )
            val report = memory.recordAndEvaluate(snapshot)
            if (report.speechSummary != null) {
                totalAnnouncementsCount++
            }
        }

        // Frame 1 provides initial narration.
        // Frames 2 to 10 have identical observations -> speechSummary must be null!
        assertEquals("Zero duplicate consecutive announcements allowed across 10 controlled frames", 1, totalAnnouncementsCount)
    }

    @Test
    fun `expired observations are pruned after stateExpiryMs`() {
        val oldSnapshot = SceneSnapshot(
            frameId = 1L,
            timestampMs = 1000L,
            detectedObjects = listOf(DetectedObject(trackingId = 1, `object` = "chair", label = "chair", position = "LEFT"))
        )
        memory.recordAndEvaluate(oldSnapshot)

        // Advance time past 4000ms expiry window
        val freshSnapshot = SceneSnapshot(
            frameId = 2L,
            timestampMs = 6000L,
            detectedObjects = listOf(DetectedObject(trackingId = 2, `object` = "table", label = "table", position = "RIGHT"))
        )
        memory.recordAndEvaluate(freshSnapshot)

        // Only the fresh snapshot should remain
        assertEquals(1, memory.getHistorySnapshotCount())
        assertEquals(2L, memory.getLatestSnapshot()?.frameId)
    }
}
