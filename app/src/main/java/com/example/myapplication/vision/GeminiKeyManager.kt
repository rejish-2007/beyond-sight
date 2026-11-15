package com.example.myapplication.vision

import android.util.Log
import com.google.ai.client.generativeai.GenerativeModel
import com.google.ai.client.generativeai.type.generationConfig
import java.util.concurrent.atomic.AtomicInteger

class GeminiKeyManager(private val keys: List<String>) {

    companion object {
        private const val TAG = "GeminiKeyManager"
        val CANDIDATE_MODELS = listOf(
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.8-flash"
        )

        fun isValidKey(key: String): Boolean {
            val trimmed = key.trim()
            return trimmed.startsWith("AIzaSy") && trimmed.length >= 35 || trimmed.startsWith("AQ.") && trimmed.length >= 10
        }
    }

    private data class KeyEntry(
        val apiKey: String,
        val model: GenerativeModel,
        var cooldownUntil: Long = 0L,
        var requestCount: Int = 0
    )

    private var currentModelIndex = 0
    private var pool: List<KeyEntry> = emptyList()
    private val currentIndex = AtomicInteger(0)

    init {
        rebuildPool()
        Log.i(TAG, "GeminiKeyManager initialized. validKeyCount=${pool.size} model='${getCurrentModelName()}'.")
        if (pool.isEmpty()) {
            Log.e(TAG, "CRITICAL: No valid Gemini API keys found starting with AIzaSy or AQ.! Check local.properties / BuildConfig.")
        }
    }

    @Synchronized
    private fun rebuildPool() {
        val activeModelName = getCurrentModelName()
        pool = keys.map { it.trim() }.filter { isValidKey(it) }.map { key ->
            KeyEntry(
                apiKey = key,
                model = GenerativeModel(
                    modelName = activeModelName,
                    apiKey = key,
                    generationConfig = generationConfig {
                        responseMimeType = "application/json"
                    }
                )
            )
        }
    }

    fun getCurrentModelName(): String = CANDIDATE_MODELS[currentModelIndex % CANDIDATE_MODELS.size]

    @Synchronized
    fun switchToNextModel(): String {
        currentModelIndex = (currentModelIndex + 1) % CANDIDATE_MODELS.size
        val nextModel = getCurrentModelName()
        Log.w(TAG, "MODEL_FAILOVER: Switching to model '$nextModel' (index $currentModelIndex)")
        rebuildPool()
        return nextModel
    }

    fun hasValidKeys(): Boolean = pool.isNotEmpty()

    fun getNextAvailableModel(): GenerativeModel? {
        if (pool.isEmpty()) return null

        val startTime = System.currentTimeMillis()
        val size = pool.size

        for (i in 0 until size) {
            val idx = (currentIndex.getAndIncrement()) % size
            val entry = pool[idx]
            if (startTime >= entry.cooldownUntil) {
                entry.requestCount++
                return entry.model
            }
        }
        return null
    }

    fun markQuotaExhausted(model: GenerativeModel, retryAfterMs: Long = 60000L) {
        val entry = pool.find { it.model === model }
        if (entry != null) {
            val now = System.currentTimeMillis()
            entry.cooldownUntil = now + retryAfterMs
            Log.w(TAG, "Key ${entry.apiKey.take(8)} exhausted. Cooling down for ${retryAfterMs / 1000}s")
        }
    }

    fun clearCooldown(model: GenerativeModel) {
        pool.find { it.model === model }?.cooldownUntil = 0L
    }

    fun getStatus(): String {
        val now = System.currentTimeMillis()
        val available = pool.count { now >= it.cooldownUntil }
        return "$available/${pool.size} available (${getCurrentModelName()})"
    }

    fun getShortestCooldownRemainingMs(): Long {
        val now = System.currentTimeMillis()
        val cooling = pool.filter { it.cooldownUntil > now }
        if (cooling.isEmpty()) return 0L
        return cooling.minOf { it.cooldownUntil - now }
    }

    fun getPoolSize() = pool.size

    fun getPerKeyStats(): Map<String, Int> {
        return pool.associate { it.apiKey.take(4) to it.requestCount }
    }
}
