package com.example.myapplication.vision

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/**
 * Unit tests for [GeminiRequestGate] ensuring the daily request quota is enforced correctly.
 */
@RunWith(RobolectricTestRunner::class)
class GeminiRequestGateTest {

    private val context: Context = ApplicationProvider.getApplicationContext()

    @Test
    fun `daily limit blocks after max requests`() {
        // Use a small per‑minute limit to avoid interference; daily limit is 18 as per contract.
        val gate = GeminiRequestGate(context, maxRequestsPerMinute = 10, dailyLimit = 18)

        // Acquire exactly the allowed number of requests – should all succeed.
        repeat(18) { i ->
            val acquired = gate.tryAcquire()
            assertTrue("Attempt ${i + 1} should be allowed", acquired)
        }

        // The next attempt must be rejected.
        val blocked = gate.tryAcquire()
        assertFalse("19th request must be blocked by daily quota", blocked)
    }
}
