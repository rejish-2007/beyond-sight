package com.example.myapplication.processor

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.example.myapplication.model.CandidateDirection
import com.example.myapplication.model.DepthAvailability
import com.example.myapplication.model.DepthStatus
import com.example.myapplication.model.DetectedObject
import com.example.myapplication.model.DirectionChoice
import com.example.myapplication.model.HazardLocation
import com.example.myapplication.model.ImageQualityStatus
import com.example.myapplication.model.PathAnalysisResult
import com.example.myapplication.model.PathSystemState
import com.example.myapplication.model.QualityStatus
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.SurfaceHazard
import com.example.myapplication.model.SurfaceHazardType
import com.example.myapplication.model.SystemHealthStatus
import com.example.myapplication.model.VisionAnalysisResult

class ComprehensivePathAnalysisManager(
    private val qualityAnalyzer: ImageQualityAnalyzer = ImageQualityAnalyzer(),
    private val walkableAnalyzer: WalkableRegionAnalyzer = WalkableRegionAnalyzer(),
    private val verticalAnalyzer: VerticalTransitionAnalyzer = VerticalTransitionAnalyzer(),
    private val junctionClassifier: JunctionClassifier = JunctionClassifier(),
    private val ttsFormatter: PathAnalysisTtsFormatter = PathAnalysisTtsFormatter()
) {

    companion object {
        private const val TAG = "ComprehensivePathMgr"
    }

    @Synchronized
    fun analyze(
        bitmap: Bitmap?,
        detectedObjects: List<DetectedObject> = emptyList(),
        roadIntelligence: RoadIntelligenceResult? = null,
        geminiResult: VisionAnalysisResult? = null,
        frameTimestampMs: Long = System.currentTimeMillis()
    ): PathAnalysisResult {
        // Step 1: Image Quality Assessment
        val quality = qualityAnalyzer.analyze(bitmap, frameTimestampMs)
        val isQualityUnusable = quality.status == QualityStatus.UNUSABLE
        val isQualityDegraded = quality.status == QualityStatus.DEGRADED

        // Step 2: Walkable-region analysis
        val walkableRegions = walkableAnalyzer.analyze(
            bitmap = bitmap,
            detectedObjects = detectedObjects,
            isImageDegradedOrUnusable = isQualityUnusable
        )

        // Step 3: Vertical transition & elevation hazard analysis
        val verticalTransitions = verticalAnalyzer.analyze(
            bitmap = bitmap,
            geminiHazards = geminiResult?.hazards ?: emptyList(),
            geminiScene = geminiResult?.effectiveScene ?: ""
        )

        // Step 4: Surface hazard assessment
        val surfaceHazards = evaluateSurfaceHazards(geminiResult?.hazards ?: emptyList(), geminiResult?.effectiveScene ?: "")

        // Step 5: Route and junction geometry classification
        val junction = junctionClassifier.classify(
            walkableRegions = walkableRegions,
            roadIntelligence = roadIntelligence,
            aiScene = geminiResult?.effectiveScene ?: ""
        )

        // Step 6: Candidate direction estimation
        val candidateDirections = evaluateCandidateDirections(
            walkableRegions = walkableRegions,
            verticalTransitions = verticalTransitions,
            isQualityUnusable = isQualityUnusable
        )

        // Step 7: Depth status (Monocular camera guard: strictly UNAVAILABLE)
        val depthStatus = DepthStatus(
            mode = DepthAvailability.UNAVAILABLE,
            note = "Monocular RGB camera cannot provide verified physical distance. DISTANCE_STATUS = UNAVAILABLE."
        )

        // Step 8: System health and uncertainty state
        val (healthState, summary) = determineSystemHealth(
            quality = quality,
            verticalTransitions = verticalTransitions,
            surfaceHazards = surfaceHazards,
            candidateDirections = candidateDirections
        )
        val systemHealth = SystemHealthStatus(state = healthState, summary = summary)

        // Compute overall confidence score
        val overallConfidence = when {
            isQualityUnusable -> 0.1f
            isQualityDegraded -> 0.45f
            else -> 0.85f
        }

        val intermediateResult = PathAnalysisResult(
            timestamp = System.currentTimeMillis(),
            systemHealth = systemHealth,
            imageQuality = quality,
            walkableRegions = walkableRegions,
            surfaceHazards = surfaceHazards,
            verticalTransitions = verticalTransitions,
            junctionGeometry = junction,
            candidateDirections = candidateDirections,
            depthStatus = depthStatus,
            spokenAdvice = null,
            overallConfidence = overallConfidence
        )

        // Step 9: Formulate truthful, factual speech advice
        val spoken = ttsFormatter.formatAdvice(intermediateResult)
        val finalResult = intermediateResult.copy(spokenAdvice = spoken)

        Log.d(TAG, "PathAnalysis: state=$healthState, directions=${candidateDirections.map { it.direction }}, speech='$spoken'")
        return finalResult
    }

    fun analyzeByteArray(
        frame: ByteArray,
        detectedObjects: List<DetectedObject> = emptyList(),
        roadIntelligence: RoadIntelligenceResult? = null,
        geminiResult: VisionAnalysisResult? = null,
        frameTimestampMs: Long = System.currentTimeMillis()
    ): PathAnalysisResult {
        val bitmap = try {
            BitmapFactory.decodeByteArray(frame, 0, frame.size)
        } catch (e: Exception) {
            null
        }

        val result = analyze(bitmap, detectedObjects, roadIntelligence, geminiResult, frameTimestampMs)
        bitmap?.recycle()
        return result
    }

    private fun evaluateSurfaceHazards(hazards: List<String>, scene: String): List<SurfaceHazard> {
        val result = mutableListOf<SurfaceHazard>()
        val combined = (hazards.joinToString(" ") + " " + scene).lowercase()

        if (combined.contains("wet") || combined.contains("spill") || combined.contains("slippery") || combined.contains("puddle")) {
            result.add(
                SurfaceHazard(
                    type = SurfaceHazardType.POTENTIAL_SLIP_OR_WET,
                    confidence = 0.85f,
                    location = HazardLocation.FULL_WIDTH,
                    details = "Surface appears reflective, wet, or slippery."
                )
            )
        }

        if (combined.contains("uneven") || combined.contains("rough ground") || combined.contains("gravel")) {
            result.add(
                SurfaceHazard(
                    type = SurfaceHazardType.UNEVEN_SURFACE,
                    confidence = 0.80f,
                    location = HazardLocation.CENTER,
                    details = "Uneven walking terrain detected."
                )
            )
        }

        if (combined.contains("crack") || combined.contains("hole") || combined.contains("depression")) {
            result.add(
                SurfaceHazard(
                    type = SurfaceHazardType.CRACK_OR_DEPRESSION,
                    confidence = 0.82f,
                    location = HazardLocation.CENTER,
                    details = "Surface crack or depression observed."
                )
            )
        }

        if (combined.contains("tactile paving") || combined.contains("braille block")) {
            result.add(
                SurfaceHazard(
                    type = SurfaceHazardType.TACTILE_PAVING,
                    confidence = 0.90f,
                    location = HazardLocation.CENTER,
                    details = "Tactile paving guide detected on floor."
                )
            )
        }

        if (combined.contains("debris") || combined.contains("loose") || combined.contains("scattered")) {
            result.add(
                SurfaceHazard(
                    type = SurfaceHazardType.LOOSE_MATERIAL_SUSPECTED,
                    confidence = 0.75f,
                    location = HazardLocation.CENTER,
                    details = "Loose material or debris suspected on pathway."
                )
            )
        }

        return result
    }

    private fun evaluateCandidateDirections(
        walkableRegions: com.example.myapplication.model.WalkableRegionInfo,
        verticalTransitions: List<com.example.myapplication.model.VerticalTransition>,
        isQualityUnusable: Boolean
    ): List<CandidateDirection> {
        if (isQualityUnusable) {
            return listOf(
                CandidateDirection(
                    direction = DirectionChoice.STOP_AND_VERIFY,
                    openness = RegionStatus.UNKNOWN,
                    reason = "Camera quality unusable for visual direction analysis.",
                    uncertaintyWarning = "Cannot verify walking direction visually."
                )
            )
        }

        // If descending stairs or drop-off detected, stop immediately
        val criticalVertical = verticalTransitions.firstOrNull { it.requiresImmediateCaution }
        if (criticalVertical != null) {
            return listOf(
                CandidateDirection(
                    direction = DirectionChoice.STOP_AND_VERIFY,
                    openness = RegionStatus.BLOCKED,
                    reason = "Critical vertical transition detected: ${criticalVertical.details}",
                    uncertaintyWarning = "Immediate fall hazard. Do not proceed without physical confirmation."
                )
            )
        }

        val directions = mutableListOf<CandidateDirection>()

        // Center lane candidate
        if (walkableRegions.centerRegion == RegionStatus.OPEN) {
            directions.add(
                CandidateDirection(
                    direction = DirectionChoice.STRAIGHT,
                    openness = RegionStatus.OPEN,
                    reason = "Center path visually appears unblocked.",
                    uncertaintyWarning = "Visual openness does not guarantee physical floor integrity."
                )
            )
        }

        // Left lane candidate
        if (walkableRegions.leftRegion == RegionStatus.OPEN) {
            directions.add(
                CandidateDirection(
                    direction = DirectionChoice.LEFT,
                    openness = RegionStatus.OPEN,
                    reason = "Left passage visually appears open.",
                    uncertaintyWarning = "Verify passage opening with cane or hand."
                )
            )
        }

        // Right lane candidate
        if (walkableRegions.rightRegion == RegionStatus.OPEN) {
            directions.add(
                CandidateDirection(
                    direction = DirectionChoice.RIGHT,
                    openness = RegionStatus.OPEN,
                    reason = "Right passage visually appears open.",
                    uncertaintyWarning = "Verify passage opening with cane or hand."
                )
            )
        }

        // If no candidate lanes are open, require stop and verify
        if (directions.isEmpty()) {
            directions.add(
                CandidateDirection(
                    direction = DirectionChoice.STOP_AND_VERIFY,
                    openness = RegionStatus.BLOCKED,
                    reason = "All visible forward lanes are constrained or blocked.",
                    uncertaintyWarning = "Path appears obstructed. Pause and inspect surroundings."
                )
            )
        }

        return directions
    }

    private fun determineSystemHealth(
        quality: ImageQualityStatus,
        verticalTransitions: List<com.example.myapplication.model.VerticalTransition>,
        surfaceHazards: List<SurfaceHazard>,
        candidateDirections: List<CandidateDirection>
    ): Pair<PathSystemState, String> {
        return when {
            quality.isObstructed ->
                Pair(PathSystemState.VIEW_OBSTRUCTED, "Camera view is obstructed or blank")
            quality.status == QualityStatus.UNUSABLE ->
                Pair(PathSystemState.LOW_IMAGE_QUALITY, "Image quality unusable (${quality.details})")
            quality.status == QualityStatus.DEGRADED ->
                Pair(PathSystemState.LOW_IMAGE_QUALITY, "Image quality degraded: ${quality.details}")
            verticalTransitions.any { it.requiresImmediateCaution } ->
                Pair(PathSystemState.POTENTIAL_HAZARD_DETECTED, "Immediate vertical transition detected ahead")
            surfaceHazards.isNotEmpty() ->
                Pair(PathSystemState.POTENTIAL_HAZARD_DETECTED, "Surface hazards identified in walking path")
            candidateDirections.firstOrNull()?.direction == DirectionChoice.STOP_AND_VERIFY ->
                Pair(PathSystemState.POTENTIAL_HAZARD_DETECTED, "Forward path appears obstructed")
            else ->
                Pair(PathSystemState.OBSERVATION_AVAILABLE, "Monocular visual path observation active")
        }
    }
}
