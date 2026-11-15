package com.example.myapplication.vision

import org.junit.Assert.*
import org.junit.Before
import org.junit.Test

class GeminiModelFailoverTest {

    private lateinit var keyManager: GeminiKeyManager

    @Before
    fun setUp() {
        // Initialize with empty keys to test model list, candidate failover, and key validation
        // without instantiating Java 17 bytecode from Google GenerativeModel on Java 11 test runner
        keyManager = GeminiKeyManager(emptyList())
    }

    @Test
    fun `primary model starts with fastest verified candidate gemini-3_5-flash-lite`() {
        assertEquals("gemini-3.5-flash-lite", keyManager.getCurrentModelName())
    }

    @Test
    fun `candidate models list contains exactly the four verified candidates`() {
        val expected = listOf(
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.8-flash"
        )
        assertEquals(expected, GeminiKeyManager.CANDIDATE_MODELS)
    }

    @Test
    fun `switchToNextModel advances sequentially through candidate list with wraparound`() {
        assertEquals("gemini-3.5-flash-lite", keyManager.getCurrentModelName())

        // 1st failover -> gemini-3.6-flash
        val model2 = keyManager.switchToNextModel()
        assertEquals("gemini-3.6-flash", model2)
        assertEquals("gemini-3.6-flash", keyManager.getCurrentModelName())

        // 2nd failover -> gemini-3.5-flash
        val model3 = keyManager.switchToNextModel()
        assertEquals("gemini-3.5-flash", model3)
        assertEquals("gemini-3.5-flash", keyManager.getCurrentModelName())

        // 3rd failover -> gemini-3.8-flash
        val model4 = keyManager.switchToNextModel()
        assertEquals("gemini-3.8-flash", model4)
        assertEquals("gemini-3.8-flash", keyManager.getCurrentModelName())

        // 4th failover -> wraps back to primary gemini-3.5-flash-lite
        val modelWrap = keyManager.switchToNextModel()
        assertEquals("gemini-3.5-flash-lite", modelWrap)
        assertEquals("gemini-3.5-flash-lite", keyManager.getCurrentModelName())
    }

    @Test
    fun `isValidKey correctly distinguishes authentic keys from malformed strings`() {
        assertTrue(GeminiKeyManager.isValidKey("AIzaSyValidLengthKeyAtLeastThirtyFiveCharsLong"))
        assertTrue(GeminiKeyManager.isValidKey("AQ.ValidLengthFormatForAlternateKeyType"))

        assertFalse(GeminiKeyManager.isValidKey("AIzaSyTooShort"))
        assertFalse(GeminiKeyManager.isValidKey("invalid-prefix-key-12345678901234567890"))
        assertFalse(GeminiKeyManager.isValidKey(""))
        assertFalse(GeminiKeyManager.isValidKey("   "))
    }

    @Test
    fun `empty key pool logs critical and hasValidKeys returns false`() {
        assertFalse(keyManager.hasValidKeys())
        assertNull(keyManager.getNextAvailableModel())
        assertEquals(0, keyManager.getPoolSize())
        assertEquals(0L, keyManager.getShortestCooldownRemainingMs())
    }
}
