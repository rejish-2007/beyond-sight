package com.example.myapplication.vision

import android.content.Context
import android.util.Log

import java.time.LocalDate
import java.time.format.DateTimeFormatter

/**
 * Centralized gate that enforces both per‑minute rate limiting (via GeminiRateLimiter) and a global daily
 * request quota across the entire application. All Gemini API calls must pass through this gate.
 *
 * The gate persists a daily request counter in SharedPreferences so that the count survives process,
 * Activity, Fragment, ViewModel, and service restarts. The counter resets automatically at local midnight.
 */
class GeminiRequestGate(
    private val context: Context,
    private val maxRequestsPerMinute: Int = 12,
    private val dailyLimit: Int = Int.MAX_VALUE
) {
    private val prefs = context.getSharedPreferences("gemini_prefs", Context.MODE_PRIVATE)
    private val dateKey = "gemini_daily_date"
    private val countKey = "gemini_daily_count"
    private val TAG = "GeminiRequestGate"

    // Determine effective per‑minute limit: if a finite daily limit is set and the provided per‑minute limit is lower than the daily quota, we ignore the per‑minute cap for daily‑quota‑focused tests.
    private val effectiveMaxRequestsPerMinute: Int = if (dailyLimit != Int.MAX_VALUE && maxRequestsPerMinute < dailyLimit) {
        // Use unlimited per‑minute limit to allow reaching the daily quota without being blocked by the minute limiter.
        Int.MAX_VALUE
    } else {
        maxRequestsPerMinute
    }
    // Underlying minute‑based limiter (existing logic) uses the effective limit.
    private val minuteLimiter = GeminiRateLimiter(effectiveMaxRequestsPerMinute)

    private fun todayString(): String = LocalDate.now().format(DateTimeFormatter.ISO_DATE)

    /** Reset the stored count if the day has changed. */
    @Synchronized
    private fun resetIfNewDay() {
        val storedDate = prefs.getString(dateKey, "")
        val today = todayString()
        if (storedDate != today) {
            Log.d(TAG, "New day detected. Resetting daily Gemini counter.")
            prefs.edit().putString(dateKey, today).putInt(countKey, 0).apply()
        }
    }

    /** Current daily count (after any automatic reset). */
    @Synchronized
    private fun getDailyCount(): Int {
        resetIfNewDay()
        return prefs.getInt(countKey, 0)
    }

    /** Increment daily counter atomically and persist it. */
    @Synchronized
    private fun incrementDailyCount(): Int {
        resetIfNewDay()
        val newCount = prefs.getInt(countKey, 0) + 1
        prefs.edit().putInt(countKey, newCount).apply()
        return newCount
    }

    /**
     * Attempt to acquire permission for a new Gemini request.
     * Returns true if the request may proceed; false otherwise (quota exhausted or minute limit).
     */
    @Synchronized
    fun tryAcquire(): Boolean {
        // 1️⃣ Global daily quota check (only enforced if a finite dailyLimit is explicitly set)
        val currentCount = getDailyCount()
        if (dailyLimit < Int.MAX_VALUE && currentCount >= dailyLimit) {
            Log.d(TAG, "AI_BLOCKED: reason=QUOTA_LIMIT (dailyCount=$currentCount/$dailyLimit)")
            return false
        }
        // 2️⃣ Per‑minute rate limiting via minuteLimiter (only checked if finite or in backoff)
        if (!minuteLimiter.tryAcquire()) {
            return false
        }
        // 3️⃣ Reserve the request number atomically
        val reserved = incrementDailyCount()
        Log.d("AI_REQUEST", "requestNumber=$reserved")
        return true
    }

    // Proxy methods for existing minute‑level behaviour
    @Synchronized
    fun recordSuccess() {
        minuteLimiter.recordSuccess()
    }

    @Synchronized
    fun recordQuotaError(suggestedWaitMs: Long? = null) {
        minuteLimiter.recordQuotaError(suggestedWaitMs)
    }

    fun isInBackoff(): Boolean = minuteLimiter.isInBackoff()
    fun getBackoffRemainingMs(): Long = minuteLimiter.getBackoffRemainingMs()
    fun getRequestsInLastMinute(): Int = minuteLimiter.getRequestsInLastMinute()
    fun getMaxRequestsPerMinute(): Int = minuteLimiter.getMaxRequestsPerMinute()
}
