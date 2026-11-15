package com.example.myapplication.processor

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.voice.TtsManager
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [30])
class EventDeduplicatorTest {

    private lateinit var context: Context
    private lateinit var deduplicator: EventDeduplicator

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        deduplicator = EventDeduplicator(context, cooldownMs = 4000L)
    }

    @Test
    fun `BUG-006 regression - speech narration uses displayLabel rather than coarse object label`() {
        // ML Kit produces coarse class "home item", but Gemini/semantic enrichment set label = "water bottle"
        val enrichedObject = DetectedObject(
            trackingId = 1,
            `object` = "home item",
            label = "water bottle",
            confidence = 0.9f,
            position = "CENTER",
            pathRisk = "LOW"
        )

        val alerts = deduplicator.processObjects(listOf(enrichedObject))
        assertEquals(1, alerts.size)
        val (speech, priority) = alerts[0]

        // Speech must use specific "water bottle", NOT the coarse taxonomy category "home item"
        assertTrue("Speech should contain 'water bottle' but was '$speech'", speech.contains("water bottle"))
        assertFalse("Speech must NOT contain coarse 'home item' but was '$speech'", speech.contains("home item"))
        assertEquals("water bottle ahead.", speech)
        assertEquals(TtsManager.Priority.MEDIUM, priority) // CENTER position defaults to MEDIUM
    }

    @Test
    fun `fallback to raw object when label is null or blank`() {
        val rawObject = DetectedObject(
            trackingId = 2,
            `object` = "chair",
            label = null,
            confidence = 0.85f,
            position = "LEFT",
            pathRisk = "LOW"
        )

        val alerts = deduplicator.processObjects(listOf(rawObject))
        assertEquals(1, alerts.size)
        val (speech, _) = alerts[0]

        assertEquals("chair at LEFT.", speech)
    }

    @Test
    fun `critical risk maps to CRITICAL priority`() {
        val criticalObj = DetectedObject(
            trackingId = 3,
            `object` = "car",
            label = "approaching car",
            confidence = 0.95f,
            position = "CENTER",
            pathRisk = "CRITICAL"
        )

        val alerts = deduplicator.processObjects(listOf(criticalObj))
        assertEquals(1, alerts.size)
        assertEquals(TtsManager.Priority.CRITICAL, alerts[0].second)
    }

    @Test
    fun `identical object within cooldown is deduplicated`() {
        val obj = DetectedObject(
            trackingId = 4,
            `object` = "table",
            label = "dining table",
            confidence = 0.85f,
            position = "RIGHT",
            pathRisk = "LOW"
        )

        val firstAlerts = deduplicator.processObjects(listOf(obj))
        assertEquals(1, firstAlerts.size)

        // Process same object immediately
        val secondAlerts = deduplicator.processObjects(listOf(obj))
        assertEquals(0, secondAlerts.size)
    }
}
