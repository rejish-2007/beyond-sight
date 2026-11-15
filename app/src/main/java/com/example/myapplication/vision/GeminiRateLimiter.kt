package com.example.myapplication.vision

import java.util.concurrent.atomic.AtomicInteger

class GeminiRateLimiter(private val maxRequestsPerMinute: Int = Int.MAX_VALUE) {
    private val TAG = "GeminiRateLimiter"
    private val requestTimestamps = mutableListOf<Long>()
    private var backoffDelayMs = 0L
    private var lastQuotaErrorTimestamp = 0L
    private val currentRetryCount = AtomicInteger(0)

    @Synchronized
    fun tryAcquire(): Boolean {
        val currentTime = System.currentTimeMillis()
        
        // 1. Check exponential backoff (enforces provider error / 429 delays)
        if (backoffDelayMs > 0) {
            val elapsed = currentTime - lastQuotaErrorTimestamp
            if (elapsed < backoffDelayMs) {
                android.util.Log.d(TAG, "Rate limited: In backoff. Remaining: ${backoffDelayMs - elapsed}ms")
                return false
            }
        }

        // If no artificial per-minute limit is set, proceed immediately
        if (maxRequestsPerMinute == Int.MAX_VALUE || maxRequestsPerMinute <= 0) {
            return true
        }

        // 2. Minimum interval enforcement to prevent bursting (when a finite limit is explicitly configured)
        val minInterval = 60000L / maxRequestsPerMinute
        val lastRequest = requestTimestamps.lastOrNull() ?: 0L
        if (currentTime - lastRequest < minInterval) {
            return false
        }

        // 3. Sliding window rate limiting
        val oneMinuteAgo = currentTime - 60000
        requestTimestamps.removeIf { it < oneMinuteAgo }

        return if (requestTimestamps.size < maxRequestsPerMinute) {
            requestTimestamps.add(currentTime)
            true
        } else {
            android.util.Log.d(TAG, "Rate limited: Max requests reached (${requestTimestamps.size}/$maxRequestsPerMinute)")
            false
        }
    }

    @Synchronized
    fun recordQuotaError(suggestedWaitMs: Long? = null) {
        val currentTime = System.currentTimeMillis()
        
        // Avoid double-counting errors from concurrent requests in the same burst
        if (currentTime - lastQuotaErrorTimestamp < 2000) {
            android.util.Log.d(TAG, "Quota error burst detected, ignoring redundant error record")
            return
        }

        // If it's been more than 3 minutes since last error, reset retry count
        if (currentTime - lastQuotaErrorTimestamp > 180000) {
            currentRetryCount.set(0)
        }
        
        lastQuotaErrorTimestamp = currentTime
        val retry = currentRetryCount.incrementAndGet()
        
        // Exponential backoff with jitter for retryable failures
        val jitterMs = (Math.random() * 1500).toLong()
        val calculatedBackoff = (Math.pow(1.5, retry.toDouble()) * 5000).toLong() + jitterMs
        
        backoffDelayMs = if (suggestedWaitMs != null) {
            // Respect server, but cap at 2 mins to prevent permanent freeze
            (suggestedWaitMs + (jitterMs / 2)).coerceAtMost(120000L)
        } else {
            calculatedBackoff.coerceAtMost(60000L)
        }
        
        android.util.Log.w(TAG, "Quota error recorded. Backoff set to ${backoffDelayMs}ms (retry #$retry, suggested: $suggestedWaitMs)")
    }

    @Synchronized
    fun recordSuccess() {
        backoffDelayMs = 0L
        currentRetryCount.set(0)
    }

    @Synchronized
    fun getRequestsInLastMinute(): Int {
        val oneMinuteAgo = System.currentTimeMillis() - 60000
        requestTimestamps.removeIf { it < oneMinuteAgo }
        return requestTimestamps.size
    }
    
    @Synchronized
    fun getBackoffRemainingMs(): Long {
        if (backoffDelayMs <= 0) return 0
        val currentTime = System.currentTimeMillis()
        val remaining = backoffDelayMs - (currentTime - lastQuotaErrorTimestamp)
        return remaining.coerceAtLeast(0)
    }

    fun getMaxRequestsPerMinute() = maxRequestsPerMinute
    
    fun isInBackoff(): Boolean {
        val currentTime = System.currentTimeMillis()
        return backoffDelayMs > 0 && (currentTime - lastQuotaErrorTimestamp < backoffDelayMs)
    }
}
