package com.example.myapplication.vision

import android.util.Log
import com.example.myapplication.model.DetectedObject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

class ObjectTracker(
    private val staleTimeoutMs: Long = 700L // 700 ms hysteresis (~10 frames)
) {
    private data class TrackedEntry(
        val trackingId: Int,
        var detectedObject: DetectedObject,
        var lastSeenTimestamp: Long,
        var totalHits: Int = 1
    )

    private val activeTrackedMap = ConcurrentHashMap<Int, TrackedEntry>()
    private val nextId = AtomicInteger(1)

    private val _trackedObjects = MutableStateFlow<List<DetectedObject>>(emptyList())
    val trackedObjects: StateFlow<List<DetectedObject>> = _trackedObjects.asStateFlow()

    companion object {
        private const val TAG = "ObjectTracker"
        private val GENERIC_TAXONOMY = setOf(
            "object", "home good", "home item", "fashion good", "fashion item",
            "food", "plant", "place", "unknown", "item"
        )
    }

    @Synchronized
    fun update(incomingObjects: List<DetectedObject>): List<DetectedObject> {
        val now = System.currentTimeMillis()

        // 1. Purge stale objects based on source expiry (700 ms for ML Kit / local, 3000 ms for Gemini)
        val iterator = activeTrackedMap.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val ttl = if (entry.value.detectedObject.source.contains("gemini", ignoreCase = true)) 3000L else staleTimeoutMs
            if (now - entry.value.lastSeenTimestamp > ttl) {
                Log.d("[BS][TRACKER]", "PURGED_ID=${entry.key} label='${entry.value.detectedObject.displayLabel}' source='${entry.value.detectedObject.source}' age=${now - entry.value.lastSeenTimestamp}ms")
                iterator.remove()
            }
        }

        Log.d("[BS][TRACKER]", "INPUT=${incomingObjects.size}")

        if (incomingObjects.isEmpty()) {
            val currentList = activeTrackedMap.values.map { it.detectedObject }
            _trackedObjects.value = currentList
            Log.d("[BS][TRACKER]", "ACTIVE=${currentList.size}")
            return currentList
        }

        val matchedTrackedIds = mutableSetOf<Int>()

        for (incoming in incomingObjects) {
            val label = incoming.displayLabel.trim().lowercase()
            var bestMatch: TrackedEntry? = null
            var bestMatchScore = 0.0f

            for ((id, tracked) in activeTrackedMap) {
                if (matchedTrackedIds.contains(id)) continue
                val trackedLabel = tracked.detectedObject.displayLabel.trim().lowercase()

                var score = 0.0f
                val isTrackedGeneric = GENERIC_TAXONOMY.contains(trackedLabel)
                val isIncomingGeneric = GENERIC_TAXONOMY.contains(label)
                if (label == trackedLabel || label.contains(trackedLabel) || trackedLabel.contains(label)) {
                    score += 0.6f
                } else if (isTrackedGeneric && !isIncomingGeneric) {
                    // Gemini enriching generic ML Kit detection: class compatibility bonus
                    score += 0.35f
                } else if (!isTrackedGeneric && isIncomingGeneric) {
                    // Local ML Kit detection matching existing enriched track: class compatibility bonus
                    score += 0.35f
                }

                if (incoming.position.equals(tracked.detectedObject.position, ignoreCase = true)) {
                    score += 0.3f
                }

                val iou = calculateIoU(incoming.effectiveBoundingBox, tracked.detectedObject.effectiveBoundingBox)
                score += (iou * 0.5f)

                if (score > 0.4f && score > bestMatchScore) {
                    bestMatchScore = score
                    bestMatch = tracked
                }
            }

            if (bestMatch != null) {
                matchedTrackedIds.add(bestMatch.trackingId)
                bestMatch.lastSeenTimestamp = now
                bestMatch.totalHits++

                // CRITICAL LABEL PRESERVATION: Keep rich semantic label from Gemini if incoming local ML Kit is generic
                val existingLabel = bestMatch.detectedObject.displayLabel
                val incomingLabel = incoming.displayLabel
                val isExistingGeneric = GENERIC_TAXONOMY.contains(existingLabel.lowercase().trim())
                val isIncomingGenericNow = GENERIC_TAXONOMY.contains(incomingLabel.lowercase().trim())
                val finalLabel = when {
                    isIncomingGenericNow && !isExistingGeneric -> existingLabel
                    !isIncomingGenericNow && isExistingGeneric -> incomingLabel
                    !isIncomingGenericNow -> incomingLabel
                    else -> existingLabel
                }

                val finalSource = when {
                    bestMatch.detectedObject.source.contains("gemini", ignoreCase = true) && incoming.source.contains("ml", ignoreCase = true) -> "GEMINI+ML_KIT"
                    incoming.source.isNotBlank() -> incoming.source
                    else -> bestMatch.detectedObject.source
                }

                val updatedObj = incoming.copy(
                    trackingId = bestMatch.trackingId,
                    label = finalLabel,
                    `object` = finalLabel,
                    source = finalSource,
                    lastSeenTimestamp = now
                )
                bestMatch.detectedObject = updatedObj
                Log.d("[BS][TRACKER]", "MATCHED_ID=${bestMatch.trackingId} label='$finalLabel' source='$finalSource'")
            } else {
                val assignedId = incoming.trackingId?.takeIf { it > 0 && !activeTrackedMap.containsKey(it) }
                    ?: nextId.getAndIncrement()

                val newObj = incoming.copy(
                    trackingId = assignedId,
                    lastSeenTimestamp = now
                )
                val newEntry = TrackedEntry(
                    trackingId = assignedId,
                    detectedObject = newObj,
                    lastSeenTimestamp = now,
                    totalHits = 1
                )
                activeTrackedMap[assignedId] = newEntry
                matchedTrackedIds.add(assignedId)
                Log.d("[BS][TRACKER]", "NEW_ID=$assignedId label='${newObj.displayLabel}' source='${newObj.source}'")
            }
        }

        val updatedList = activeTrackedMap.values.map { it.detectedObject }
        _trackedObjects.value = updatedList
        Log.d("[BS][TRACKER]", "ACTIVE=${updatedList.size}")
        return updatedList
    }

    @Synchronized
    fun purgeStale(now: Long = System.currentTimeMillis()): List<DetectedObject> {
        var removedAny = false
        val iterator = activeTrackedMap.entries.iterator()
        while (iterator.hasNext()) {
            val entry = iterator.next()
            val ttl = if (entry.value.detectedObject.source.contains("gemini", ignoreCase = true)) 3000L else staleTimeoutMs
            if (now - entry.value.lastSeenTimestamp > ttl) {
                Log.d(TAG, "PURGED_STALE id=${entry.key} label='${entry.value.detectedObject.displayLabel}'")
                iterator.remove()
                removedAny = true
            }
        }
        if (removedAny) {
            val currentList = activeTrackedMap.values.map { it.detectedObject }
            _trackedObjects.value = currentList
        }
        return _trackedObjects.value
    }

    fun getTrackedCount(): Int = _trackedObjects.value.size

    @Synchronized
    fun clear() {
        activeTrackedMap.clear()
        _trackedObjects.value = emptyList()
    }

    private fun calculateIoU(boxA: List<Float>?, boxB: List<Float>?): Float {
        if (boxA == null || boxB == null || boxA.size < 4 || boxB.size < 4) return 0f
        val yminA = boxA[0]; val xminA = boxA[1]; val ymaxA = boxA[2]; val xmaxA = boxA[3]
        val yminB = boxB[0]; val xminB = boxB[1]; val ymaxB = boxB[2]; val xmaxB = boxB[3]

        val interYmin = maxOf(yminA, yminB)
        val interXmin = maxOf(xminA, xminB)
        val interYmax = minOf(ymaxA, ymaxB)
        val interXmax = minOf(xmaxA, xmaxB)

        val interWidth = maxOf(0f, interXmax - interXmin)
        val interHeight = maxOf(0f, interYmax - interYmin)
        val interArea = interWidth * interHeight

        val areaA = maxOf(0f, xmaxA - xminA) * maxOf(0f, ymaxA - yminA)
        val areaB = maxOf(0f, xmaxB - xminB) * maxOf(0f, ymaxB - yminB)

        val unionArea = areaA + areaB - interArea
        return if (unionArea > 0f) interArea / unionArea else 0f
    }
}
