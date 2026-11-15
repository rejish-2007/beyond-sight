package com.example.myapplication.processor

import android.util.Log
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.PathSafety
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.WalkableRegionInfo
import java.util.concurrent.ConcurrentLinkedDeque

/**
 * SceneSnapshot represents a single immutable point-in-time observation of the visual environment.
 */
data class SceneSnapshot(
    val frameId: Long,
    val timestampMs: Long = System.currentTimeMillis(),
    val detectedObjects: List<DetectedObject> = emptyList(),
    val walkableRegionInfo: WalkableRegionInfo? = null,
    val roadIntelligence: RoadIntelligenceResult? = null,
    val pathSafety: PathSafety = PathSafety.UNKNOWN,
    val confidence: Float = 0.8f
) {
    val objectLabels: Set<String>
        get() = detectedObjects.map { it.displayLabel.lowercase().trim() }.filter { it.isNotEmpty() }.toSet()

    val trackingIds: Set<Int>
        get() = detectedObjects.mapNotNull { it.trackingId }.toSet()
}

/**
 * SceneChangeReport summarizes meaningful perceptual changes between the current frame
 * and recent temporal scene memory.
 */
data class SceneChangeReport(
    val hasSignificantChange: Boolean,
    val newObjects: List<DetectedObject> = emptyList(),
    val confirmedDisappearedObjects: List<DetectedObject> = emptyList(),
    val movedObjects: List<Pair<DetectedObject, String>> = emptyList(), // (object, oldZone -> newZone)
    val walkableAreaChanged: Boolean = false,
    val hazardStatusChanged: Boolean = false,
    val speechSummary: String? = null
)

/**
 * TemporalSceneMemory maintains the last 5 valid scene states to reason across consecutive frames,
 * prevent repetitive narration, and detect genuine scene changes.
 */
class TemporalSceneMemory(
    private val maxHistorySize: Int = 5,
    private val stateExpiryMs: Long = 4000L,
    private val disappearanceConfirmationFrames: Int = 3
) {
    companion object {
        private const val TAG = "TemporalSceneMemory"
    }

    private val history = ConcurrentLinkedDeque<SceneSnapshot>()
    private val activeConfirmedObjects = mutableMapOf<Int, DetectedObject>() // trackingId -> last seen object
    private val missedDetectionsCounter = mutableMapOf<Int, Int>() // trackingId -> consecutive missed count
    private var lastSpokenSummary: String? = null

    /**
     * Ingests a new scene snapshot, prunes expired states, and computes a SceneChangeReport.
     */
    @Synchronized
    fun recordAndEvaluate(snapshot: SceneSnapshot): SceneChangeReport {
        val now = snapshot.timestampMs

        // 1. Prune expired or overflow history
        while (history.size >= maxHistorySize) {
            history.pollFirst()
        }
        val iterator = history.iterator()
        while (iterator.hasNext()) {
            val item = iterator.next()
            if ((now - item.timestampMs) > stateExpiryMs) {
                iterator.remove()
            }
        }

        val previousSnapshot = history.peekLast()
        history.addLast(snapshot)

        // If this is the initial snapshot, announce initial meaningful objects
        if (previousSnapshot == null) {
            val meaningful = snapshot.detectedObjects.filter {
                !it.displayLabel.equals("object", ignoreCase = true)
            }
            val initialSpeech = if (meaningful.isNotEmpty()) {
                val parts = meaningful.take(3).map { "${it.displayLabel} at ${it.position.uppercase()}" }
                parts.joinToString(". ") + "."
            } else null

            for (obj in snapshot.detectedObjects) {
                obj.trackingId?.let {
                    activeConfirmedObjects[it] = obj
                    missedDetectionsCounter[it] = 0
                }
            }
            lastSpokenSummary = initialSpeech
            return SceneChangeReport(
                hasSignificantChange = meaningful.isNotEmpty(),
                newObjects = meaningful,
                speechSummary = initialSpeech
            )
        }

        // 2. Detect Newly Appearing Objects
        val prevTrackingIds = previousSnapshot.trackingIds
        val prevLabels = previousSnapshot.objectLabels

        val newObjects = snapshot.detectedObjects.filter { obj ->
            val id = obj.trackingId
            if (id != null) {
                !prevTrackingIds.contains(id)
            } else {
                !prevLabels.contains(obj.displayLabel.lowercase().trim())
            }
        }

        // 3. Track Missed Detections for Robust Disappearance (Requires 3 consecutive missed frames)
        val currentTrackingIds = snapshot.trackingIds
        val confirmedDisappeared = mutableListOf<DetectedObject>()

        // Register all currently observed objects
        for (obj in snapshot.detectedObjects) {
            obj.trackingId?.let {
                activeConfirmedObjects[it] = obj
                missedDetectionsCounter[it] = 0
            }
        }

        // Check all previously confirmed objects for missing status
        val activeIterator = activeConfirmedObjects.entries.iterator()
        while (activeIterator.hasNext()) {
            val entry = activeIterator.next()
            val id = entry.key
            if (!currentTrackingIds.contains(id)) {
                val currentCount = (missedDetectionsCounter[id] ?: 0) + 1
                missedDetectionsCounter[id] = currentCount
                if (currentCount >= disappearanceConfirmationFrames) {
                    confirmedDisappeared.add(entry.value)
                    activeIterator.remove()
                    missedDetectionsCounter.remove(id)
                }
            }
        }
        val movedObjects = mutableListOf<Pair<DetectedObject, String>>()
        for (currentObj in snapshot.detectedObjects) {
            val id = currentObj.trackingId ?: continue
            val matchedPrev = previousSnapshot.detectedObjects.firstOrNull { it.trackingId == id }
            if (matchedPrev != null && !matchedPrev.position.equals(currentObj.position, ignoreCase = true)) {
                movedObjects.add(currentObj to "${matchedPrev.position.uppercase()} to ${currentObj.position.uppercase()}")
            }
        }

        // 5. Detect Walkable Area Changes
        val walkableAreaChanged = snapshot.walkableRegionInfo?.corridorState != previousSnapshot.walkableRegionInfo?.corridorState &&
                snapshot.walkableRegionInfo != null && previousSnapshot.walkableRegionInfo != null

        // 6. Detect Hazard Escalation
        val hazardStatusChanged = snapshot.pathSafety != previousSnapshot.pathSafety &&
                snapshot.pathSafety != PathSafety.UNKNOWN

        val hasSignificantChange = newObjects.isNotEmpty() ||
                confirmedDisappeared.isNotEmpty() ||
                movedObjects.isNotEmpty() ||
                walkableAreaChanged ||
                hazardStatusChanged

        // 7. Anti-Duplicate Speech Synthesis
        var candidateSpeech: String? = null
        if (hasSignificantChange) {
            val speechParts = mutableListOf<String>()
            for (obj in newObjects.take(2)) {
                if (!obj.displayLabel.equals("object", ignoreCase = true)) {
                    speechParts.add("${obj.displayLabel} ahead on ${obj.position.uppercase()}")
                }
            }
            for ((obj, moveDesc) in movedObjects.take(1)) {
                speechParts.add("${obj.displayLabel} moved $moveDesc")
            }
            if (hazardStatusChanged && snapshot.pathSafety == PathSafety.UNSAFE) {
                speechParts.add("Caution: path safety escalated to unsafe")
            }

            val constructed = speechParts.joinToString(". ").trim()
            if (constructed.isNotEmpty() && constructed != lastSpokenSummary) {
                candidateSpeech = "$constructed."
                lastSpokenSummary = candidateSpeech
            }
        }

        return SceneChangeReport(
            hasSignificantChange = hasSignificantChange,
            newObjects = newObjects,
            confirmedDisappearedObjects = confirmedDisappeared,
            movedObjects = movedObjects,
            walkableAreaChanged = walkableAreaChanged,
            hazardStatusChanged = hazardStatusChanged,
            speechSummary = candidateSpeech
        )
    }

    fun getHistorySnapshotCount(): Int = history.size

    fun getLatestSnapshot(): SceneSnapshot? = history.peekLast()

    @Synchronized
    fun clear() {
        history.clear()
        activeConfirmedObjects.clear()
        missedDetectionsCounter.clear()
        lastSpokenSummary = null
    }
}
