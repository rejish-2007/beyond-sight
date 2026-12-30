package com.example.myapplication.vision

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.example.myapplication.model.*
import com.google.ai.client.generativeai.GenerativeModel
import com.google.ai.client.generativeai.type.GenerateContentResponse
import com.google.ai.client.generativeai.type.content
import kotlinx.serialization.json.Json

class GeminiVisionAnalyzer(
    val keyManager: GeminiKeyManager,
    private val requestGate: com.example.myapplication.vision.GeminiRequestGate
) : VisionAnalyzer {

    private val json = Json { 
        ignoreUnknownKeys = true 
        coerceInputValues = true
    }

    override suspend fun analyzeFrame(
        image: ByteArray,
        prompt: String?,
        language: AppLanguage
    ): Result<VisionAnalysisResult> {
        val isFreeformPrompt = prompt != null
        val basePrompt = prompt ?: PROMPT
        val languageInstruction = """
            
            IMPORTANT: You MUST respond ONLY in ${language.displayName} using its native script for the 'scene', 'scene_summary', and 'speech' text fields.
            JSON keys and enum values (like "GOOD", "UNKNOWN", "SAFE", "HIGH", "CENTER") must remain in English for system compatibility.
        """.trimIndent()

        val fullPrompt = if (isFreeformPrompt) {
            basePrompt + "\nRespond concisely in ${language.displayName}."
        } else {
            basePrompt + languageInstruction
        }

        if (image.isEmpty()) {
            return Result.failure(IllegalArgumentException("Empty image byte array"))
        }

        val bitmap = BitmapFactory.decodeByteArray(image, 0, image.size) 
            ?: return Result.failure(IllegalArgumentException("Failed to decode image byte array (size: ${image.size})"))

        try {
            if (bitmap.width <= 0 || bitmap.height <= 0) {
                return Result.failure(IllegalArgumentException("Invalid bitmap dimensions: ${bitmap.width}x${bitmap.height}"))
            }

            Log.d("AI_GEMINI", "FRAME_RECEIVED width=${bitmap.width} height=${bitmap.height} bytes=${image.size}")

            if (!keyManager.hasValidKeys()) {
                val errMsg = "GEMINI_API_KEY is missing or invalid. Please configure a valid Gemini API key in local.properties."
                Log.e(TAG, "AUTH_ERROR: $errMsg")
                return Result.failure(IllegalStateException(errMsg))
            }

            var lastError: Throwable? = null
            val poolSize = keyManager.getPoolSize()
            val maxAttempts = (poolSize * GeminiKeyManager.CANDIDATE_MODELS.size).coerceAtMost(6)
            
            for (attempt in 1..maxAttempts) {
                val model = keyManager.getNextAvailableModel() 
                    ?: break // All keys in pool are cooling down

                val startTime = System.currentTimeMillis()
                val currentModelName = keyManager.getCurrentModelName()
                try {
                    Log.d("[BS][AI]", "REQUEST_STARTED model=$currentModelName attempt=$attempt/$maxAttempts timestamp=$startTime")
                    val response = callGemini(model, bitmap, fullPrompt)
                    val latency = System.currentTimeMillis() - startTime
                    val responseText = response.text ?: ""
                    
                    Log.d("[BS][AI]", "RESPONSE_RECEIVED latency=${latency}ms length=${responseText.length}")
                    
                    if (responseText.isBlank()) {
                        val finishReason = response.candidates.firstOrNull()?.finishReason?.name ?: "UNKNOWN"
                        throw IllegalStateException("Empty response from Gemini (finishReason: $finishReason)")
                    }

                    Log.d("[BS][PARSER]", "START")
                    val result = try {
                        val cleanedResponse = extractJson(responseText)
                        val decoded = json.decodeFromString<VisionAnalysisResult>(cleanedResponse)
                        
                        val validObjects = decoded.objects.filter { 
                            it.label?.uppercase() != "UNKNOWN" && it.`object`.uppercase() != "UNKNOWN" && it.confidence >= 0.1f
                        }.map { it.copy(source = "GEMINI") }

                        val mappedRoadIntel = if (decoded.path != null) {
                            val pathTypeStr = decoded.path.type.uppercase()
                            val roadState = when (pathTypeStr) {
                                "STRAIGHT", "STRAIGHT_CORRIDOR", "ROAD", "PAVEMENT" -> RoadState.STRAIGHT
                                "LEFT_CORNER", "CURVE_LEFT" -> RoadState.CURVE_LEFT
                                "RIGHT_CORNER", "CURVE_RIGHT" -> RoadState.CURVE_RIGHT
                                else -> RoadState.UNKNOWN
                            }
                            val interType = when (pathTypeStr) {
                                "T_JUNCTION" -> IntersectionType.T_JUNCTION
                                "FOUR_WAY_JUNCTION", "INTERSECTION" -> IntersectionType.INTERSECTION
                                else -> IntersectionType.NONE
                            }
                            val pathwayTypeEnum = try {
                                PathwayType.valueOf(pathTypeStr)
                            } catch (e: Exception) {
                                PathwayType.UNKNOWN
                            }
                            RoadIntelligenceResult(
                                roadState = roadState,
                                intersectionType = interType,
                                pathSafety = PathSafety.SAFE,
                                confidence = 0.85f,
                                pathwayType = pathwayTypeEnum,
                                reason = decoded.guidance?.reason ?: decoded.scene_summary
                            )
                        } else {
                            decoded.roadIntelligence
                        }

                        Log.d("[BS][PARSER]", "OBJECTS_PARSED=${validObjects.size} (JSON source=GEMINI)")
                        decoded.copy(
                            objects = validObjects,
                            roadIntelligence = mappedRoadIntel
                        )
                    } catch (e: Exception) {
                        Log.d("[BS][PARSER]", "JSON_PARSER_EXCEPTION (graceful fallback): ${e.message}")
                        VisionAnalysisResult(
                            scene = responseText.trim(),
                            objects = emptyList(),
                            roadIntelligence = null
                        )
                    }
                    
                    keyManager.clearCooldown(model)
                    Log.d(TAG, "Gemini call successful. Scene: ${result.effectiveScene.take(40)}")
                    return Result.success(result)
                } catch (e: com.google.ai.client.generativeai.type.QuotaExceededException) {
                    val latency = System.currentTimeMillis() - startTime
                    val retryMs = extractRetryMs(e.message ?: "") ?: 60000L
                    Log.w(TAG, "DIAGNOSTIC [QuotaExceededException]: timestamp=$startTime attempt=$attempt duration=${latency}ms retryMs=$retryMs msg=${sanitizeLog(e.message)}")
                    keyManager.markQuotaExhausted(model, retryMs)
                    requestGate.recordQuotaError(retryMs)
                    lastError = e
                } catch (e: com.google.ai.client.generativeai.type.ServerException) {
                    val latency = System.currentTimeMillis() - startTime
                    val httpCode = extractHttpCode(e.message ?: "")
                    Log.e(TAG, "DIAGNOSTIC [ServerException]: timestamp=$startTime attempt=$attempt httpCode=$httpCode duration=${latency}ms msg=${sanitizeLog(e.message)}", e)
                    if (httpCode == 404 || httpCode == 503 || e.message?.contains("not found", ignoreCase = true) == true || e.message?.contains("UNAVAILABLE", ignoreCase = true) == true) {
                        keyManager.switchToNextModel()
                    }
                    lastError = e
                } catch (e: Exception) {
                    val latency = System.currentTimeMillis() - startTime
                    val httpCode = extractHttpCode(e.message ?: "")
                    Log.e(TAG, "DIAGNOSTIC [${e::class.java.simpleName}]: timestamp=$startTime attempt=$attempt httpCode=$httpCode duration=${latency}ms msg=${sanitizeLog(e.message)}", e)
                    if (httpCode == 404 || httpCode == 503 || e.message?.contains("not found", ignoreCase = true) == true || e.message?.contains("UNAVAILABLE", ignoreCase = true) == true) {
                        keyManager.switchToNextModel()
                    }
                    lastError = e
                }
            }

            return Result.failure(lastError ?: IllegalStateException("No available API keys or pool exhausted"))
        } finally {
            if (!bitmap.isRecycled) {
                bitmap.recycle()
            }
        }
    }

    private fun sanitizeLog(message: String?): String {
        if (message == null) return "null"
        return message.replace(Regex("AIzaSy[A-Za-z0-9_-]{33}"), "AIzaSy***")
            .replace(Regex("AQ\\.[A-Za-z0-9_-]{40,}"), "AQ.***")
    }

    private fun extractHttpCode(message: String): Int {
        val regex = Regex("\\b([45]\\d\\d)\\b")
        val match = regex.find(message)
        return match?.groupValues?.get(1)?.toIntOrNull() ?: 500
    }

    private fun extractRetryMs(message: String): Long? {
        val regex = Regex("retry in ([0-9.]+)s", RegexOption.IGNORE_CASE)
        val match = regex.find(message)
        return match?.groupValues?.get(1)?.toDoubleOrNull()?.let { (it * 1000).toLong() }
    }

    private fun extractJson(text: String): String {
        val start = text.indexOf('{')
        val end = text.lastIndexOf('}')
        return if (start != -1 && end != -1 && end > start) {
            text.substring(start, end + 1)
        } else {
            text
        }
    }

    private suspend fun callGemini(model: GenerativeModel, bitmap: Bitmap, prompt: String): GenerateContentResponse {
        val inputContent = content {
            image(bitmap)
            text(prompt)
        }
        return model.generateContent(inputContent)
    }

    companion object {
        private const val TAG = "GeminiVisionAnalyzer"
        private const val PROMPT = """
            You are the vision assistant for BEYOND SIGHT, an assistive navigation system for visually impaired users.
            Analyze ONLY what is visually verifiable in the current frame. Never invent, assume, or guess objects, distances, or safety.

            Return strictly valid JSON following this schema:
            {
              "image_quality": "GOOD",
              "scene_summary": "Brief factual summary of current scene",
              "path": {
                "type": "UNKNOWN",
                "forward": "clear",
                "left": "uncertain",
                "right": "uncertain"
              },
              "objects": [
                {
                  "label": "person",
                  "confidence": 0.85,
                  "position": "CENTER",
                  "in_walking_path": "uncertain",
                  "pathRisk": "HIGH"
                }
              ],
              "hazards": [],
              "guidance": {
                "state": "UNKNOWN",
                "reason": "Insufficient visual evidence",
                "requires_user_verification": true
              },
              "speech": "Path is straight. Person ahead."
            }

            SPATIAL POSITIONS:
            - LEFT (0-40% width), CENTER (40-60% width), RIGHT (60-100% width).

            PATHWAY TYPES:
            STRAIGHT_CORRIDOR, T_JUNCTION, FOUR_WAY_JUNCTION, Y_JUNCTION, LEFT_CORNER, RIGHT_CORNER,
            DEAD_END, NARROW_PASSAGE, OPEN_AREA, DOORWAY, RAMP, STAIRS_UP, STAIRS_DOWN, SINGLE_STEP,
            RAISED_THRESHOLD, FOOTBRIDGE, UNDERPASS, CROSSWALK, PAVEMENT, ROAD, PATH_FORK, BLOCKED_PATH, UNKNOWN.
            Indoor rooms MUST default path type to "UNKNOWN".

            HAZARD PRIORITIES:
            Drop-offs, stairs down, holes, approaching vehicles, wet floors, wires, protruding obstacles.
        """
    }
}
