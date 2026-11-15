package com.example.myapplication.model

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
enum class QualityStatus {
    @SerialName("ADEQUATE") ADEQUATE,
    @SerialName("DEGRADED") DEGRADED,
    @SerialName("UNUSABLE") UNUSABLE
}

@Serializable
enum class ExposureCondition {
    @SerialName("NORMAL") NORMAL,
    @SerialName("LOW_LIGHT") LOW_LIGHT,
    @SerialName("OVEREXPOSED") OVEREXPOSED,
    @SerialName("GLARE") GLARE
}

@Serializable
data class ImageQualityStatus(
    val status: QualityStatus = QualityStatus.ADEQUATE,
    val blurScore: Float = 100f,
    val isBlurry: Boolean = false,
    val brightnessScore: Float = 128f,
    val exposureCondition: ExposureCondition = ExposureCondition.NORMAL,
    val isObstructed: Boolean = false,
    val frameTimestampMs: Long = 0L,
    val frameAgeMs: Long = 0L,
    val isStale: Boolean = false,
    val details: String? = null
)

@Serializable
enum class RegionStatus {
    @SerialName("OPEN") OPEN,
    @SerialName("CONSTRAINED") CONSTRAINED,
    @SerialName("BLOCKED") BLOCKED,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
enum class CorridorState {
    @SerialName("WIDE") WIDE,
    @SerialName("NARROW") NARROW,
    @SerialName("RESTRICTED") RESTRICTED,
    @SerialName("BLOCKED") BLOCKED,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class WalkableRegionInfo(
    val leftRegion: RegionStatus = RegionStatus.UNKNOWN,
    val centerRegion: RegionStatus = RegionStatus.UNKNOWN,
    val rightRegion: RegionStatus = RegionStatus.UNKNOWN,
    val corridorState: CorridorState = CorridorState.UNKNOWN,
    val estimatedGroundAreaFraction: Float = 0.5f,
    val hasVisiblePathBoundary: Boolean = false,
    val notes: String? = null
)

@Serializable
enum class SurfaceHazardType {
    @SerialName("NONE") NONE,
    @SerialName("UNEVEN_SURFACE") UNEVEN_SURFACE,
    @SerialName("POTENTIAL_SLIP_OR_WET") POTENTIAL_SLIP_OR_WET,
    @SerialName("LOOSE_MATERIAL_SUSPECTED") LOOSE_MATERIAL_SUSPECTED,
    @SerialName("CRACK_OR_DEPRESSION") CRACK_OR_DEPRESSION,
    @SerialName("TACTILE_PAVING") TACTILE_PAVING,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
enum class HazardLocation {
    @SerialName("LEFT") LEFT,
    @SerialName("CENTER") CENTER,
    @SerialName("RIGHT") RIGHT,
    @SerialName("FULL_WIDTH") FULL_WIDTH,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class SurfaceHazard(
    val type: SurfaceHazardType = SurfaceHazardType.NONE,
    val confidence: Float = 0.5f,
    val location: HazardLocation = HazardLocation.UNKNOWN,
    val details: String? = null
)

@Serializable
enum class VerticalTransitionType {
    @SerialName("NONE") NONE,
    @SerialName("STAIRS_UP") STAIRS_UP,
    @SerialName("STAIRS_DOWN") STAIRS_DOWN,
    @SerialName("RAMP_UP") RAMP_UP,
    @SerialName("RAMP_DOWN") RAMP_DOWN,
    @SerialName("KERB_OR_STEP") KERB_OR_STEP,
    @SerialName("DROP_OFF_SUSPECTED") DROP_OFF_SUSPECTED,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class VerticalTransition(
    val type: VerticalTransitionType = VerticalTransitionType.NONE,
    val confidence: Float = 0.5f,
    val location: HazardLocation = HazardLocation.CENTER,
    val requiresImmediateCaution: Boolean = false,
    val details: String? = null
)

@Serializable
enum class JunctionType {
    @SerialName("STRAIGHT_PATH") STRAIGHT_PATH,
    @SerialName("LEFT_TURN") LEFT_TURN,
    @SerialName("RIGHT_TURN") RIGHT_TURN,
    @SerialName("T_JUNCTION") T_JUNCTION,
    @SerialName("FOUR_WAY_INTERSECTION") FOUR_WAY_INTERSECTION,
    @SerialName("DOORWAY_OR_PASSAGE") DOORWAY_OR_PASSAGE,
    @SerialName("DEAD_END") DEAD_END,
    @SerialName("BLOCKED_PATH") BLOCKED_PATH,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class JunctionGeometry(
    val type: JunctionType = JunctionType.STRAIGHT_PATH,
    val confidence: Float = 0.5f,
    val description: String? = null
)

@Serializable
enum class DirectionChoice {
    @SerialName("STRAIGHT") STRAIGHT,
    @SerialName("SLIGHT_LEFT") SLIGHT_LEFT,
    @SerialName("SLIGHT_RIGHT") SLIGHT_RIGHT,
    @SerialName("LEFT") LEFT,
    @SerialName("RIGHT") RIGHT,
    @SerialName("STOP_AND_VERIFY") STOP_AND_VERIFY,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class CandidateDirection(
    val direction: DirectionChoice = DirectionChoice.UNKNOWN,
    val openness: RegionStatus = RegionStatus.UNKNOWN,
    val reason: String = "",
    val uncertaintyWarning: String? = null
)

@Serializable
enum class DepthAvailability {
    @SerialName("UNAVAILABLE") UNAVAILABLE,
    @SerialName("ESTIMATED_RELATIVE") ESTIMATED_RELATIVE,
    @SerialName("CALIBRATED_DEPTH") CALIBRATED_DEPTH
}

@Serializable
data class DepthStatus(
    val mode: DepthAvailability = DepthAvailability.UNAVAILABLE,
    val note: String = "Monocular RGB camera cannot provide verified physical distance. DISTANCE_STATUS = UNAVAILABLE."
)

@Serializable
enum class PathSystemState {
    @SerialName("OBSERVATION_AVAILABLE") OBSERVATION_AVAILABLE,
    @SerialName("POTENTIAL_HAZARD_DETECTED") POTENTIAL_HAZARD_DETECTED,
    @SerialName("UNCERTAIN") UNCERTAIN,
    @SerialName("VIEW_OBSTRUCTED") VIEW_OBSTRUCTED,
    @SerialName("LOW_IMAGE_QUALITY") LOW_IMAGE_QUALITY,
    @SerialName("CAMERA_ERROR") CAMERA_ERROR,
    @SerialName("INFERENCE_ERROR") INFERENCE_ERROR,
    @SerialName("DEPTH_UNAVAILABLE") DEPTH_UNAVAILABLE
}

@Serializable
data class SystemHealthStatus(
    val state: PathSystemState = PathSystemState.OBSERVATION_AVAILABLE,
    val summary: String = "System operational with monocular visual observation"
)

@Serializable
data class PathAnalysisResult(
    val timestamp: Long = System.currentTimeMillis(),
    val systemHealth: SystemHealthStatus = SystemHealthStatus(),
    val imageQuality: ImageQualityStatus = ImageQualityStatus(),
    val walkableRegions: WalkableRegionInfo = WalkableRegionInfo(),
    val surfaceHazards: List<SurfaceHazard> = emptyList(),
    val verticalTransitions: List<VerticalTransition> = emptyList(),
    val junctionGeometry: JunctionGeometry = JunctionGeometry(),
    val candidateDirections: List<CandidateDirection> = emptyList(),
    val depthStatus: DepthStatus = DepthStatus(),
    val spokenAdvice: String? = null,
    val overallConfidence: Float = 0.5f
)
