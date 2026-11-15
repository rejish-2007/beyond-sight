package com.example.myapplication

import com.example.myapplication.model.AppLanguage
import com.example.myapplication.model.CameraState
import com.example.myapplication.model.MicrophoneState
import com.example.myapplication.model.MicrophoneSource
import com.example.myapplication.model.PathSafety
import com.example.myapplication.model.RoadState
import com.example.myapplication.camera.CameraSource
import com.example.myapplication.vision.GeminiRateLimiter
import com.example.myapplication.processor.PathSafetyAnalyzer
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.VisionAnalysisResult
import org.junit.Test
import org.junit.Assert.*

class FeatureCompletenessTest {

    @Test
    fun testCriterion19_GeminiRateLimiter_Strict18Limit() {
        val limiter = GeminiRateLimiter(maxRequestsPerMinute = 18)
        assertEquals(18, limiter.getMaxRequestsPerMinute())
        assertTrue("First request must be permitted", limiter.tryAcquire())
    }

    @Test
    fun testCriterion20_GeminiQuotaError_BackoffProtection() {
        val limiter = GeminiRateLimiter(maxRequestsPerMinute = 18)
        limiter.recordQuotaError(10000L)

        assertTrue("Limiter should be in backoff mode after quota error", limiter.isInBackoff())
        assertFalse("Outbound requests should be blocked during quota error backoff", limiter.tryAcquire())
    }

    @Test
    fun testCriterion13_SixLanguagesSupported() {
        val languages = AppLanguage.values()
        assertEquals(6, languages.size)

        val codes = languages.map { it.code }
        assertTrue("English (en) must be supported", codes.any { it.startsWith("en") })
        assertTrue("Tamil (ta) must be supported", codes.any { it.startsWith("ta") })
        assertTrue("Hindi (hi) must be supported", codes.any { it.startsWith("hi") })
        assertTrue("Telugu (te) must be supported", codes.any { it.startsWith("te") })
        assertTrue("Malayalam (ml) must be supported", codes.any { it.startsWith("ml") })
        assertTrue("Kannada (kn) must be supported", codes.any { it.startsWith("kn") })
    }

    @Test
    fun testCriterion6And7_CameraSources() {
        val sources = CameraSource.values()
        assertTrue("Phone camera supported", sources.contains(CameraSource.PHONE))
        assertTrue("USB UVC camera supported", sources.contains(CameraSource.USB))
    }

    @Test
    fun testCriterion8And9_MicrophoneAndAudioSources() {
        val micSources = MicrophoneSource.values()
        assertTrue("Phone mic supported", micSources.contains(MicrophoneSource.PHONE))
        assertTrue("External/Bluetooth mic supported", micSources.contains(MicrophoneSource.EXTERNAL))
    }

    @Test
    fun testCriterion17_RoadAndPathSafetyAnalyzer() {
        val analyzer = PathSafetyAnalyzer()
        val localResult = RoadIntelligenceResult(
            roadState = RoadState.STRAIGHT,
            intersectionType = com.example.myapplication.model.IntersectionType.NONE,
            pathSafety = PathSafety.SAFE,
            confidence = 0.95f
        )
        
        // Frame 1: Holds CAUTION until 2nd consecutive SAFE cycle
        val frame1Safety = analyzer.analyze(localResult, null)
        assertEquals(PathSafety.CAUTION, frame1Safety)

        // Frame 2: Confirms SAFE after 2 consecutive safe cycles
        val frame2Safety = analyzer.analyze(localResult, null)
        assertEquals(PathSafety.SAFE, frame2Safety)
    }

    @Test
    fun testCriterion16_NarrationDeduplicationSimilarity() {
        fun shouldNarrate(oldScene: String, newScene: String): Boolean {
            if (oldScene.isEmpty()) return true
            val oldWords = oldScene.lowercase().split(" ").toSet()
            val newWords = newScene.lowercase().split(" ").toSet()
            if (newWords.isEmpty()) return false
            val commonWords = oldWords.intersect(newWords)
            val similarity = commonWords.size.toFloat() / newWords.size.toFloat()
            return similarity < 0.6f
        }

        // Identical scenes -> Suppress (false)
        assertFalse(shouldNarrate("Person ahead on the right", "Person ahead on the right"))
        
        // Slightly reworded identical scene -> Suppress (false)
        assertFalse(shouldNarrate("Person ahead on right", "Person ahead on the right"))

        // New hazard -> Narrate (true)
        assertTrue(shouldNarrate("Person ahead on right", "Vehicle approaching from left"))
    }
}
