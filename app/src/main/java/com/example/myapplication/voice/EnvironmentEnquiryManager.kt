package com.example.myapplication.voice

import android.util.Log
import com.example.myapplication.model.AppLanguage
import com.example.myapplication.model.VisionAnalysisResult
import com.example.myapplication.processor.FrameProcessor
import com.example.myapplication.vision.VisionAnalyzer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.launch

class EnvironmentEnquiryManager(
    @Volatile private var frameProcessor: FrameProcessor,
    private val visionAnalyzer: VisionAnalyzer,
    private val ttsManager: TtsManager,
    private val scope: CoroutineScope,
    private val selectedLanguage: StateFlow<AppLanguage>,
    private val requestGate: com.example.myapplication.vision.GeminiRequestGate,
    private val onAiSuccess: (VisionAnalysisResult?) -> Unit
) {
    fun updateFrameProcessor(newProcessor: FrameProcessor) {
        frameProcessor = newProcessor
    }
    fun askAboutEnvironment(query: String) {
        if (requestGate.isInBackoff() || !requestGate.tryAcquire()) {
            ttsManager.speak("AI is currently paused due to quota limits. Please wait.", TtsManager.Priority.MEDIUM)
            onAiSuccess(null)
            return
        }

        scope.launch(Dispatchers.IO) {
            val frame = frameProcessor.latestFrame.value ?: frameProcessor.latestFrame.firstOrNull()
            if (frame != null) {
                val prompt = """
                    You are the BEYOND SIGHT vision assistant answering a user enquiry.
                    Answer specifically about the requested query: "$query".
                    Rules:
                    - Base answer ONLY on what is clearly visible in the image.
                    - Do not invent details, assumptions, or numerical distances.
                    - If information is insufficient or unclear, say "I cannot determine that from the current camera view."
                    - Keep answer short, factual, and direct for TTS speech.
                """.trimIndent()
                val result = visionAnalyzer.analyzeFrame(frame, prompt, selectedLanguage.value)
                result.onSuccess { analysis ->
                    requestGate.recordSuccess()
                    if (analysis.scene.isNotEmpty()) {
                        ttsManager.speak(analysis.scene, TtsManager.Priority.HIGH)
                    }
                    onAiSuccess(analysis)
                }.onFailure {
                    val errorMsg = it.message ?: ""
                    if (it is com.google.ai.client.generativeai.type.QuotaExceededException) {
                        val retryMs = extractRetryMs(errorMsg)
                        requestGate.recordQuotaError(retryMs)
                        ttsManager.speak("AI is currently rate limited. Please wait a moment.", TtsManager.Priority.MEDIUM)
                    } else if (errorMsg.contains("Unable to resolve host")) {
                        ttsManager.speak("Network connection error. Please check your internet.", TtsManager.Priority.MEDIUM)
                    } else {
                        ttsManager.speak("Sorry, I couldn't analyze the environment right now.", TtsManager.Priority.MEDIUM)
                    }
                    Log.e("EnvEnquiry", "Ask failed: $errorMsg", it)
                    onAiSuccess(null) // Reset state even on failure
                }
            } else {
                ttsManager.speak("No camera frame available.", TtsManager.Priority.MEDIUM)
                onAiSuccess(null)
            }
        }
    }

    private fun extractRetryMs(message: String): Long? {
        return try {
            val regex = "retry in ([0-9.]+)([sm])".toRegex()
            val match = regex.find(message.lowercase())
            if (match != null) {
                val value = match.groupValues[1].toDouble()
                val unit = match.groupValues[2]
                if (unit == "s") (value * 1000).toLong() else value.toLong()
            } else null
        } catch (_: Exception) {
            null
        }
    }

    fun describeEnvironment() {
        if (requestGate.isInBackoff() || !requestGate.tryAcquire()) {
            ttsManager.speak("AI vision is paused for a moment.", TtsManager.Priority.LOW)
            onAiSuccess(null)
            return
        }

        scope.launch(Dispatchers.IO) {
            val frame = frameProcessor.latestFrame.value ?: frameProcessor.latestFrame.firstOrNull()
            if (frame != null) {
                val prompt = """
                    You are the vision assistant for BEYOND SIGHT. 
                    Analyze ONLY what is visually supported in the current frame.
                    Format output for direct TTS speech:
                    [Overall environment] + [Immediate obstacles/hazards] + [Spatial directions: LEFT/CENTER/RIGHT] + [Path condition].
                    Rules:
                    - Never invent, assume, or guess objects, people, or numerical distances.
                    - If something is unclear, say "unclear".
                    - Priority: Immediate hazards > Moving vehicles > Stairs/level changes > Path blocking objects > People > Doors > Signs.
                    - Use cautious language ("Path ahead appears clear"). Never claim guaranteed safety.
                    - Keep narration to 1-2 short, factual, TTS-friendly sentences.
                """.trimIndent()

                val result = visionAnalyzer.analyzeFrame(frame, prompt, selectedLanguage.value)
                result.onSuccess { analysis ->
                    requestGate.recordSuccess()
                    if (analysis.scene.isNotEmpty()) {
                        Log.d("EnvEnquiry", "Describe success: ${analysis.scene}")
                        ttsManager.speak(analysis.scene, TtsManager.Priority.MEDIUM)
                    }
                    onAiSuccess(analysis)
                }.onFailure {
                    val errorMsg = it.message ?: ""
                    if (it is com.google.ai.client.generativeai.type.QuotaExceededException) {
                        val retryMs = extractRetryMs(errorMsg)
                        requestGate.recordQuotaError(retryMs)
                        ttsManager.speak("AI quota reached. Waiting to resume.", TtsManager.Priority.LOW)
                    } else if (errorMsg.contains("Unable to resolve host")) {
                        ttsManager.speak("No network connection.", TtsManager.Priority.LOW)
                    } else {
                        ttsManager.speak("I could not analyze the scene right now.", TtsManager.Priority.MEDIUM)
                    }
                    Log.e("EnvEnquiry", "Describe failed: $errorMsg", it)
                    onAiSuccess(null)
                }
            } else {
                ttsManager.speak("Camera not ready.", TtsManager.Priority.LOW)
                onAiSuccess(null)
            }
        }
    }
}