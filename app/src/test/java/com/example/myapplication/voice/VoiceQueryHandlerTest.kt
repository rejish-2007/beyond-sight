package com.example.myapplication.voice

import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.WalkableRegionInfo
import com.example.myapplication.processor.FusedActionRecommendation
import com.example.myapplication.processor.FusedHazardAssessment
import com.example.myapplication.model.PathAnalysisResult
import com.example.myapplication.processor.PrimaryHazardCategory
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test

class VoiceQueryHandlerTest {

    private lateinit var handler: VoiceQueryHandler

    @Before
    fun setUp() {
        handler = VoiceQueryHandler(maxStaleAgeMs = 3500L)
    }

    @Test
    fun `answers 5 of 5 predefined questions accurately from current scene evidence`() {
        val now = 100000L
        val centerChair = DetectedObject(trackingId = 1, `object` = "chair", label = "office chair", position = "CENTER")
        val leftTable = DetectedObject(trackingId = 2, `object` = "table", label = "dining table", position = "LEFT")
        val rightBottle = DetectedObject(trackingId = 3, `object` = "bottle", label = "water bottle", position = "RIGHT")

        val pathResult = PathAnalysisResult(
            walkableRegions = WalkableRegionInfo(
                leftRegion = RegionStatus.OPEN,
                centerRegion = RegionStatus.BLOCKED,
                rightRegion = RegionStatus.OPEN
            )
        )

        val hazard = FusedHazardAssessment(
            timestampMs = now,
            primaryHazard = PrimaryHazardCategory.STATIC_CENTER_OBSTACLE,
            recommendation = FusedActionRecommendation.ALTERNATIVE_SUGGESTED,
            confidence = 0.85f,
            spatialZone = "CENTER",
            evidenceSources = listOf("WalkableRegionAnalyzer"),
            supportingObservations = listOf("Center path blocked"),
            conflictingObservations = emptyList(),
            spokenWarning = "Center path is blocked. Left side appears visually open."
        )

        val context = LiveSceneContext(
            timestampMs = now,
            detectedObjects = listOf(centerChair, leftTable, rightBottle),
            pathAnalysis = pathResult,
            hazardAssessment = hazard,
            isCameraActive = true
        )

        // Question 1: "What is ahead?"
        val ans1 = handler.answerQuery("What is ahead?", context, now = now)
        assertTrue("Answer 1 must report office chair ahead: '$ans1'", ans1.contains("office chair"))

        // Question 2: "Is there an obstacle?"
        val ans2 = handler.answerQuery("Is there an obstacle?", context, now = now)
        assertTrue("Answer 2 must report center obstacle: '$ans2'", ans2.contains("blocked") || ans2.contains("office chair"))

        // Question 3: "What is on my left?"
        val ans3 = handler.answerQuery("What is on my left?", context, now = now)
        assertTrue("Answer 3 must report dining table: '$ans3'", ans3.contains("dining table"))

        // Question 4: "Is the path blocked?"
        val ans4 = handler.answerQuery("Is the path blocked?", context, now = now)
        assertTrue("Answer 4 must confirm center path blocked: '$ans4'", ans4.contains("blocked"))

        // Question 5: "Are there any stairs or hazards?"
        val ans5 = handler.answerQuery("Are there any stairs or hazards?", context, now = now)
        assertTrue("Answer 5 must address hazards: '$ans5'", ans5.contains("blocked") || ans5.contains("hazard") || ans5.contains("No stairs"))
    }

    @Test
    fun `rejects stale scene observations exceeding maxStaleAgeMs`() {
        val sceneTime = 10000L
        val queryTime = 14000L // 4000ms > 3500ms threshold

        val staleContext = LiveSceneContext(
            timestampMs = sceneTime,
            detectedObjects = listOf(DetectedObject(`object` = "car", label = "car", position = "CENTER")),
            isCameraActive = true
        )

        val answer = handler.answerQuery("What is ahead?", staleContext, now = queryTime)
        assertTrue("Must state that scene is unavailable or outdated: '$answer'", answer.contains("unavailable or outdated"))
    }

    @Test
    fun `rejects query when camera is inactive`() {
        val inactiveContext = LiveSceneContext(
            timestampMs = 10000L,
            detectedObjects = emptyList(),
            isCameraActive = false
        )

        val answer = handler.answerQuery("What is ahead?", inactiveContext, now = 10100L)
        assertTrue("Must report camera unavailable: '$answer'", answer.contains("Camera is currently unavailable"))
    }
}
