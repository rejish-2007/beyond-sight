package com.example.myapplication.model

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
enum class RoadState {
    @SerialName("STRAIGHT") STRAIGHT,
    @SerialName("CURVE_LEFT") CURVE_LEFT,
    @SerialName("CURVE_RIGHT") CURVE_RIGHT,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
enum class IntersectionType {
    @SerialName("NONE") NONE,
    @SerialName("INTERSECTION") INTERSECTION,
    @SerialName("T_JUNCTION") T_JUNCTION,
    @SerialName("U_TURN") U_TURN
}

@Serializable
enum class PathSafety {
    @SerialName("SAFE") SAFE,
    @SerialName("CAUTION") CAUTION,
    @SerialName("UNSAFE") UNSAFE,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
enum class PathwayType {
    @SerialName("STRAIGHT_CORRIDOR") STRAIGHT_CORRIDOR,
    @SerialName("T_JUNCTION") T_JUNCTION,
    @SerialName("FOUR_WAY_JUNCTION") FOUR_WAY_JUNCTION,
    @SerialName("Y_JUNCTION") Y_JUNCTION,
    @SerialName("LEFT_CORNER") LEFT_CORNER,
    @SerialName("RIGHT_CORNER") RIGHT_CORNER,
    @SerialName("DEAD_END") DEAD_END,
    @SerialName("NARROW_PASSAGE") NARROW_PASSAGE,
    @SerialName("OPEN_AREA") OPEN_AREA,
    @SerialName("DOORWAY") DOORWAY,
    @SerialName("RAMP") RAMP,
    @SerialName("STAIRS_UP") STAIRS_UP,
    @SerialName("STAIRS_DOWN") STAIRS_DOWN,
    @SerialName("SINGLE_STEP") SINGLE_STEP,
    @SerialName("RAISED_THRESHOLD") RAISED_THRESHOLD,
    @SerialName("FOOTBRIDGE") FOOTBRIDGE,
    @SerialName("UNDERPASS") UNDERPASS,
    @SerialName("CROSSWALK") CROSSWALK,
    @SerialName("PAVEMENT") PAVEMENT,
    @SerialName("ROAD") ROAD,
    @SerialName("PATH_FORK") PATH_FORK,
    @SerialName("BLOCKED_PATH") BLOCKED_PATH,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
enum class GuidanceState {
    @SerialName("STRAIGHT") STRAIGHT,
    @SerialName("LEFT") LEFT,
    @SerialName("RIGHT") RIGHT,
    @SerialName("STOP") STOP,
    @SerialName("UNKNOWN") UNKNOWN
}

@Serializable
data class RoadIntelligenceResult(
    @SerialName("road_state") val roadState: RoadState = RoadState.UNKNOWN,
    @SerialName("intersection_type") val intersectionType: IntersectionType = IntersectionType.NONE,
    @SerialName("path_safety") val pathSafety: PathSafety = PathSafety.UNKNOWN,
    val confidence: Float = 0.8f,
    val pathwayType: PathwayType = PathwayType.UNKNOWN,
    val guidanceState: GuidanceState = GuidanceState.UNKNOWN,
    val reason: String? = null
)
