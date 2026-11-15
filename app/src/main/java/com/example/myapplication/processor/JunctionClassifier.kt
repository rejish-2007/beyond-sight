package com.example.myapplication.processor

import com.example.myapplication.model.CorridorState
import com.example.myapplication.model.IntersectionType
import com.example.myapplication.model.JunctionGeometry
import com.example.myapplication.model.JunctionType
import com.example.myapplication.model.PathwayType
import com.example.myapplication.model.RegionStatus
import com.example.myapplication.model.RoadIntelligenceResult
import com.example.myapplication.model.RoadState
import com.example.myapplication.model.WalkableRegionInfo

class JunctionClassifier {

    fun classify(
        walkableRegions: WalkableRegionInfo,
        roadIntelligence: RoadIntelligenceResult?,
        aiScene: String = ""
    ): JunctionGeometry {
        val sceneLower = aiScene.lowercase()

        // 1. Direct AI scene detection
        if (sceneLower.contains("door") || sceneLower.contains("doorway") || sceneLower.contains("passage entrance")) {
            return JunctionGeometry(
                type = JunctionType.DOORWAY_OR_PASSAGE,
                confidence = 0.85f,
                description = "Doorway or passage entrance visually apparent."
            )
        }

        if (sceneLower.contains("dead end") || sceneLower.contains("cul-de-sac") || sceneLower.contains("blocked end")) {
            return JunctionGeometry(
                type = JunctionType.DEAD_END,
                confidence = 0.85f,
                description = "Corridor appears to terminate in a dead end."
            )
        }

        // 2. RoadIntelligence intersection mapping
        if (roadIntelligence != null) {
            when (roadIntelligence.intersectionType) {
                IntersectionType.T_JUNCTION -> return JunctionGeometry(
                    type = JunctionType.T_JUNCTION,
                    confidence = roadIntelligence.confidence,
                    description = "T-junction detected."
                )
                IntersectionType.INTERSECTION -> return JunctionGeometry(
                    type = JunctionType.FOUR_WAY_INTERSECTION,
                    confidence = roadIntelligence.confidence,
                    description = "Four-way intersection detected."
                )
                else -> Unit
            }

            when (roadIntelligence.pathwayType) {
                PathwayType.DOORWAY -> return JunctionGeometry(
                    type = JunctionType.DOORWAY_OR_PASSAGE,
                    confidence = 0.8f,
                    description = "Doorway detected."
                )
                PathwayType.DEAD_END -> return JunctionGeometry(
                    type = JunctionType.DEAD_END,
                    confidence = 0.8f,
                    description = "Dead end ahead."
                )
                PathwayType.BLOCKED_PATH -> return JunctionGeometry(
                    type = JunctionType.BLOCKED_PATH,
                    confidence = 0.85f,
                    description = "Path physically blocked."
                )
                PathwayType.LEFT_CORNER -> return JunctionGeometry(
                    type = JunctionType.LEFT_TURN,
                    confidence = 0.75f,
                    description = "Corridor turns left."
                )
                PathwayType.RIGHT_CORNER -> return JunctionGeometry(
                    type = JunctionType.RIGHT_TURN,
                    confidence = 0.75f,
                    description = "Corridor turns right."
                )
                PathwayType.T_JUNCTION -> return JunctionGeometry(
                    type = JunctionType.T_JUNCTION,
                    confidence = 0.8f,
                    description = "T-junction ahead."
                )
                PathwayType.FOUR_WAY_JUNCTION -> return JunctionGeometry(
                    type = JunctionType.FOUR_WAY_INTERSECTION,
                    confidence = 0.8f,
                    description = "Four-way junction ahead."
                )
                else -> Unit
            }
        }

        // 3. Walkable region lane status synthesis
        if (walkableRegions.corridorState == CorridorState.BLOCKED) {
            return JunctionGeometry(
                type = JunctionType.BLOCKED_PATH,
                confidence = 0.85f,
                description = "Walking path appears obstructed across all lanes."
            )
        }

        val roadState = roadIntelligence?.roadState ?: RoadState.UNKNOWN
        return when {
            roadState == RoadState.CURVE_LEFT && walkableRegions.leftRegion != RegionStatus.BLOCKED -> JunctionGeometry(
                type = JunctionType.LEFT_TURN,
                confidence = 0.75f,
                description = "Path curves or turns to the left."
            )
            roadState == RoadState.CURVE_RIGHT && walkableRegions.rightRegion != RegionStatus.BLOCKED -> JunctionGeometry(
                type = JunctionType.RIGHT_TURN,
                confidence = 0.75f,
                description = "Path curves or turns to the right."
            )
            walkableRegions.centerRegion == RegionStatus.OPEN -> JunctionGeometry(
                type = JunctionType.STRAIGHT_PATH,
                confidence = 0.8f,
                description = "Straight corridor or pathway observed."
            )
            walkableRegions.leftRegion == RegionStatus.OPEN && walkableRegions.rightRegion == RegionStatus.OPEN -> JunctionGeometry(
                type = JunctionType.T_JUNCTION,
                confidence = 0.7f,
                description = "Center path restricted; branches left and right."
            )
            walkableRegions.leftRegion == RegionStatus.OPEN -> JunctionGeometry(
                type = JunctionType.LEFT_TURN,
                confidence = 0.7f,
                description = "Center restricted; opening on left."
            )
            walkableRegions.rightRegion == RegionStatus.OPEN -> JunctionGeometry(
                type = JunctionType.RIGHT_TURN,
                confidence = 0.7f,
                description = "Center restricted; opening on right."
            )
            else -> JunctionGeometry(
                type = JunctionType.UNKNOWN,
                confidence = 0.4f,
                description = "Corridor geometry indeterminate."
            )
        }
    }
}
