package com.example.myapplication.vision

import com.example.myapplication.model.DetectedObject
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test

class ObjectTrackerTest {

    private lateinit var tracker: ObjectTracker

    @Before
    fun setUp() {
        tracker = ObjectTracker(staleTimeoutMs = 1000L) // 1 second stale timeout for testing
    }

    @Test
    fun testSameObjectKeepsSameIdAcrossFrames() {
        val frame1 = listOf(
            DetectedObject(`object` = "laptop", confidence = 0.9f, position = "CENTER")
        )
        val result1 = tracker.update(frame1)
        assertEquals(1, result1.size)
        val id1 = result1[0].trackingId
        assertNotNull(id1)

        val frame2 = listOf(
            DetectedObject(`object` = "laptop", confidence = 0.92f, position = "CENTER")
        )
        val result2 = tracker.update(frame2)
        assertEquals(1, result2.size)
        assertEquals(id1, result2[0].trackingId)
    }

    @Test
    fun testVanishedObjectExpires() {
        val frame1 = listOf(
            DetectedObject(`object` = "bottle", confidence = 0.85f, position = "LEFT")
        )
        tracker.update(frame1)
        assertEquals(1, tracker.getTrackedCount())

        // Wait for stale timeout to elapse
        Thread.sleep(1100L)

        val activeAfterPurge = tracker.purgeStale(System.currentTimeMillis())
        assertEquals(0, activeAfterPurge.size)
        assertEquals(0, tracker.getTrackedCount())
    }

    @Test
    fun testMultipleObjectsGetDistinctIds() {
        val frame1 = listOf(
            DetectedObject(`object` = "laptop", confidence = 0.9f, position = "CENTER"),
            DetectedObject(`object` = "bottle", confidence = 0.85f, position = "RIGHT")
        )
        val result1 = tracker.update(frame1)
        assertEquals(2, result1.size)
        val id1 = result1[0].trackingId
        val id2 = result1[1].trackingId

        assertNotNull(id1)
        assertNotNull(id2)
        assertNotEquals(id1, id2)
    }
}
