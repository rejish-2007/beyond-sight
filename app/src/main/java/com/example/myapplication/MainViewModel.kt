package com.example.myapplication

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.myapplication.camera.CameraSystemManager
import com.example.myapplication.camera.CameraSource
import com.example.myapplication.model.*
import com.example.myapplication.processor.AlertManager
import com.example.myapplication.processor.EventDeduplicator
import com.example.myapplication.processor.FrameProcessor
import com.example.myapplication.vision.GeminiRequestGate
import com.example.myapplication.settings.SettingsManager
import com.example.myapplication.voice.AudioDeviceManager
import com.example.myapplication.voice.EnvironmentEnquiryManager
import com.example.myapplication.voice.SpeechRecognizerManager
import com.example.myapplication.voice.TtsManager
import com.example.myapplication.processor.RoadTrajectoryAnalyzer
import com.example.myapplication.processor.PathSafetyAnalyzer
import com.example.myapplication.processor.ComprehensivePathAnalysisManager
import com.example.myapplication.model.PathAnalysisResult
import com.example.myapplication.vision.VisionAnalyzer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

data class DebugMetrics(
    val cameraFps: Float = 0f,
    val aiFps: Float = 0f,
    val aiLatency: Long = 0,
    val localAnalysisLatency: Long = 0,
    val droppedFrames: Int = 0,
    val lastAiTimestamp: Long = 0,
    val objectCount: Int = 0,
    val ttsStatus: String = "Ready",
    val micStatus: String = "Ready",
    val bluetoothStatus: String = "Unknown",
    val networkStatus: String = "Unknown",
    val lastNarrationText: String = "None",
    val framesSkipped: Int = 0,
    val timeSinceLastNarration: String = "0s",
    val apiCallsThisMinute: Int = 0,
    val rateLimitCap: Int = 12,
    val activeKeysInfo: String = "1/1",
    val cameraState: CameraState = CameraState.INITIALIZING,
    val aiState: AiState = AiState.IDLE,
    val micState: MicrophoneState = MicrophoneState.READY,
    val networkState: NetworkState = NetworkState.UNKNOWN,
    val stageAFramesIn: Int = 0,
    val stageBDetectorInvocations: Int = 0,
    val stageCRawDetections: Int = 0,
    val stageDAfterConfFilter: Int = 0,
    val stageEAfterCoordTransform: Int = 0,
    val stageFTrackerTracks: Int = 0,
    val stageGUIReads: Int = 0,
    val lastAiError: String = "None",
    val narrationSource: String = "None",
    val currentMode: AppMode = AppMode.SEE,
    val audioOutputDevice: String = "Phone Speaker",
    val isBluetoothConnected: Boolean = false
)

class MainViewModel(
    private var _cameraSystemManager: CameraSystemManager,
    private var _frameProcessor: FrameProcessor,
    private val visionAnalyzer: VisionAnalyzer,
    private val settingsManager: SettingsManager,
    context: Context,
    private val requestGate: GeminiRequestGate = GeminiRequestGate(context = context.applicationContext)
) : ViewModel() {

    private val applicationContext = context.applicationContext
    private val TAG = "BEYOND_SIGHT"

    val cameraSystemManager get() = _cameraSystemManager
    private var frameObservationJob: Job? = null
    private var cameraFpsJob: Job? = null
    private var droppedFramesJob: Job? = null

    private val _cameraState = MutableStateFlow(CameraState.INITIALIZING)
    val cameraState = _cameraState.asStateFlow()

    private val _aiState = MutableStateFlow(AiState.IDLE)
    val aiState = _aiState.asStateFlow()

    private val _micState = MutableStateFlow(MicrophoneState.READY)
    val micState = _micState.asStateFlow()

    private val _networkState = MutableStateFlow(NetworkState.UNKNOWN)
    val networkState = _networkState.asStateFlow()

    private val _analysisResult = MutableStateFlow<VisionAnalysisResult?>(null)
    val analysisResult = _analysisResult.asStateFlow()

    private val _roadIntelligenceResult = MutableStateFlow<RoadIntelligenceResult?>(null)
    val roadIntelligenceResult = _roadIntelligenceResult.asStateFlow()

    private val _isAnalyzing = MutableStateFlow(false)
    val isAnalyzing = _isAnalyzing.asStateFlow()

    private val _error = MutableStateFlow<String?>(null)
    val error = _error.asStateFlow()

    private val _lastAlert = MutableStateFlow("System Ready")
    val lastAlert = _lastAlert.asStateFlow()

    private val isRequestInProgress = AtomicBoolean(false)

    private val ttsManager = TtsManager(applicationContext)
    private val eventDeduplicator = EventDeduplicator(applicationContext)
    private val roadTrajectoryAnalyzer = RoadTrajectoryAnalyzer()
    private val pathSafetyAnalyzer = PathSafetyAnalyzer()
    private val alertManager = AlertManager(applicationContext)
    private val objectTracker = com.example.myapplication.vision.ObjectTracker()
    val trackedObjects = objectTracker.trackedObjects
    private val localObjectDetector = com.example.myapplication.vision.LocalObjectDetector()
    private val yoloTfliteDetector = com.example.myapplication.vision.YoloTfliteDetector(applicationContext)

    private val _useLocalYolo = MutableStateFlow(false)
    val useLocalYolo = _useLocalYolo.asStateFlow()

    fun setUseLocalYolo(enabled: Boolean) {
        _useLocalYolo.value = enabled
    }

    fun toggleUseLocalYolo() {
        _useLocalYolo.value = !_useLocalYolo.value
    }

    private val pathAnalysisManager = ComprehensivePathAnalysisManager()
    private val _useComprehensivePathAnalysis = MutableStateFlow(true)
    val useComprehensivePathAnalysis = _useComprehensivePathAnalysis.asStateFlow()

    private val _pathAnalysisResult = MutableStateFlow<PathAnalysisResult?>(null)
    val pathAnalysisResult = _pathAnalysisResult.asStateFlow()

    fun setUseComprehensivePathAnalysis(enabled: Boolean) {
        _useComprehensivePathAnalysis.value = enabled
    }

    fun toggleUseComprehensivePathAnalysis() {
        _useComprehensivePathAnalysis.value = !_useComprehensivePathAnalysis.value
    }

    private var stageAFramesCounter = 0
    private var stageBInvocationsCounter = 0

    val selectedLanguage = settingsManager.selectedLanguage
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), AppLanguage.ENGLISH)

    val aiFps = settingsManager.aiFps
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), 2f)

    private val _isListening = MutableStateFlow(false)
    val isListening = _isListening.asStateFlow()

    private val _isAnsweringQuery = MutableStateFlow(false)
    val isAnsweringQuery = _isAnsweringQuery.asStateFlow()

    val ttsLanguageStatus = ttsManager.languageStatus

    private val audioDeviceManager = AudioDeviceManager(applicationContext)
    val microphoneSource = audioDeviceManager.microphoneSource

    enum class SessionState {
        AI_ACTIVE,
        AI_PAUSED
    }

    private val _sessionState = MutableStateFlow(SessionState.AI_ACTIVE)
    val sessionState = _sessionState.asStateFlow()

    private var sessionJob: Job? = null
    private var narrationLoopJob: Job? = null

    private val _isContinuousNarrationEnabled = MutableStateFlow(false)
    val isContinuousNarrationEnabled = _isContinuousNarrationEnabled.asStateFlow()

    private var lastNarratedScene: String = ""
    private var lastNarrationTime: Long = 0L
    private var framesSkippedCount = 0

    private val _debugMetrics = MutableStateFlow(DebugMetrics())
    val debugMetrics = _debugMetrics.asStateFlow()

    private var aiFrameCount = 0
    private var lastAiFpsTimestamp = 0L

    private val speechRecognizerManager = SpeechRecognizerManager(
        context = applicationContext,
        onResult = { query -> askAboutEnvironment(query) },
        onError = { msg ->
            _isListening.value = false
            _lastAlert.value = "Mic Error: $msg"
        }
    )
    private val environmentEnquiryManager = EnvironmentEnquiryManager(
        _frameProcessor, visionAnalyzer, ttsManager, viewModelScope, selectedLanguage,
        requestGate = requestGate,
        onAiSuccess = { result ->
            updateAiSuccessTimestamp()
            _isAnsweringQuery.value = false
            if (result != null) {
                _analysisResult.value = result
                _aiState.value = AiState.SUCCESS
                objectTracker.update(result.objects)
                val currentFrame = _frameProcessor.latestFrame.value
                val localRoadResult = if (currentFrame != null) roadTrajectoryAnalyzer.analyze(currentFrame) else RoadIntelligenceResult(RoadState.UNKNOWN, IntersectionType.NONE, PathSafety.SAFE, 0f)
                val fusedSafety = pathSafetyAnalyzer.analyze(localRoadResult, result)
                if (result.roadIntelligence != null && result.roadIntelligence.roadState != RoadState.UNKNOWN) {
                    _roadIntelligenceResult.value = result.roadIntelligence.copy(pathSafety = fusedSafety)
                }
                _debugMetrics.update {
                    it.copy(
                        objectCount = objectTracker.getTrackedCount(),
                        aiState = AiState.SUCCESS
                    )
                }
            }
        }
    )

    private val _currentMode = MutableStateFlow(AppMode.SEE)
    val currentMode = _currentMode.asStateFlow()

    fun setMode(mode: AppMode) {
        if (_currentMode.value == mode) return
        Log.d(TAG, "Mode transition: " + _currentMode.value + " -> " + mode)
        _currentMode.value = mode
        when (mode) {
            AppMode.SEE -> {
                if (_isListening.value) {
                    speechRecognizerManager.stopListening()
                    _isListening.value = false
                }
                ttsManager.speak("See mode active.", TtsManager.Priority.MEDIUM)
            }
            AppMode.HEAR -> {
                ttsManager.stop()
                toggleSpeechRecognition()
            }
            AppMode.TRANSLATE -> {
                ttsManager.speak("Translate mode. Selected language is " + selectedLanguage.value.displayName + ".", TtsManager.Priority.MEDIUM)
            }
        }
        _debugMetrics.update { it.copy(currentMode = mode) }
    }

    init {
        Log.d(TAG, "ViewModel Initialized")
        val initialModel = (visionAnalyzer as? com.example.myapplication.vision.GeminiVisionAnalyzer)?.keyManager?.getCurrentModelName() ?: "non-gemini"
        Log.d("AI_GEMINI", "MODEL=$initialModel")
        startSessionController()
        startFrameObservation()
        observeProcessorMetrics()
        startMetricsUpdater()
        startNarrationLoop()
        observeSettingsChanges()
    }

    private fun startSessionController() {
        sessionJob?.cancel()
        sessionJob = viewModelScope.launch {
            _sessionState.value = SessionState.AI_ACTIVE
            Log.d("AI_TIMING", "STATE=ACTIVE_CONTINUOUS")
        }
    }

    fun updateHardwareReferences(newManager: CameraSystemManager, newProcessor: FrameProcessor) {
        if (_frameProcessor === newProcessor && _cameraSystemManager === newManager) return

        Log.d(TAG, "Refreshing hardware references after recreation")
        _cameraSystemManager = newManager
        _frameProcessor = newProcessor
        _frameProcessor.setMaxFps(aiFps.value)
        environmentEnquiryManager.updateFrameProcessor(newProcessor)

        startFrameObservation()
        observeProcessorMetrics()
    }

    private var lastAnalyzedFrame: ByteArray? = null
    private var lastAnalyzedTimestamp: Long = 0L

    private fun isMeaningfulFrameChange(newFrame: ByteArray): Boolean {
        val prev = lastAnalyzedFrame ?: return true
        if (newFrame.size != prev.size) return true

        val step = 64
        var totalDiff = 0L
        var count = 0
        var i = 0
        while (i < newFrame.size) {
            val b1 = newFrame[i].toInt() and 0xFF
            val b2 = prev[i].toInt() and 0xFF
            totalDiff += Math.abs(b1 - b2)
            count++
            i += step
        }
        if (count == 0) return true
        val avgDiff = totalDiff.toDouble() / count
        return avgDiff > 12.0
    }

    private data class LocalPipelineOutcome(
        val invokedDetector: Boolean,
        val rawCount: Int,
        val confFilteredCount: Int,
        val coordTransformCount: Int,
        val trackerTracksCount: Int,
        val uiReadsCount: Int,
        val roadResult: RoadIntelligenceResult,
        val comprehensiveResult: PathAnalysisResult?
    )

    private fun startFrameObservation() {
        frameObservationJob?.cancel()
        frameObservationJob = _frameProcessor.localFrames
            .onEach { processed ->
                stageAFramesCounter++
                val localStart = System.currentTimeMillis()
                val bitmap = processed.bitmap
                val frame = processed.jpegBytes
                val useLocalYoloFlag = _useLocalYolo.value
                val useComprehensive = _useComprehensivePathAnalysis.value
                val currentRoadResult = _roadIntelligenceResult.value
                val currentGeminiResult = _analysisResult.value

                // Run all CPU/pixel work (detection, tracking, path & road analysis) on Dispatchers.Default,
                // keeping UI/Main thread free for Compose rendering.
                val outcome = withContext(Dispatchers.Default) {
                    try {
                        if (!bitmap.isRecycled) {
                            // Both Phone (CameraSelector.DEFAULT_BACK_CAMERA) and USB cameras are rear/forward-facing, not mirrored.
                            val isFront = false
                            val detectionResult = if (useLocalYoloFlag && yoloTfliteDetector.isModelAvailable) {
                                try {
                                    yoloTfliteDetector.detectObjects(bitmap, isFrontCamera = isFront)
                                } catch (e: Exception) {
                                    Log.w(TAG, "YOLO detector failed, falling back to ML Kit: ${e.message}")
                                    localObjectDetector.detectObjects(bitmap, rotationDegrees = 0, isFrontCamera = isFront)
                                }
                            } else {
                                localObjectDetector.detectObjects(bitmap, rotationDegrees = 0, isFrontCamera = isFront)
                            }

                            val activeTracks = objectTracker.update(detectionResult.objects)
                            val uiReads = objectTracker.trackedObjects.value.size
                            val comprehensive = if (useComprehensive) {
                                pathAnalysisManager.analyze(
                                    bitmap = bitmap,
                                    detectedObjects = activeTracks,
                                    roadIntelligence = currentRoadResult,
                                    geminiResult = currentGeminiResult,
                                    frameTimestampMs = processed.timestampMs
                                )
                            } else {
                                null
                            }
                            val road = roadTrajectoryAnalyzer.analyzeBitmap(bitmap)

                            LocalPipelineOutcome(
                                invokedDetector = true,
                                rawCount = detectionResult.rawDetectionsCount,
                                confFilteredCount = detectionResult.afterConfidenceFilterCount,
                                coordTransformCount = detectionResult.afterCoordinateTransformCount,
                                trackerTracksCount = activeTracks.size,
                                uiReadsCount = uiReads,
                                roadResult = road,
                                comprehensiveResult = comprehensive
                            )
                        } else {
                            objectTracker.purgeStale()
                            LocalPipelineOutcome(
                                invokedDetector = false,
                                rawCount = 0,
                                confFilteredCount = 0,
                                coordTransformCount = 0,
                                trackerTracksCount = 0,
                                uiReadsCount = objectTracker.trackedObjects.value.size,
                                roadResult = RoadIntelligenceResult(RoadState.UNKNOWN, IntersectionType.NONE, PathSafety.UNKNOWN, 0f),
                                comprehensiveResult = null
                            )
                        }
                    } finally {
                        if (!bitmap.isRecycled) {
                            bitmap.recycle()
                        }
                    }
                }

                if (outcome.invokedDetector) {
                    stageBInvocationsCounter++
                }
                val rawCount = outcome.rawCount
                val confFilteredCount = outcome.confFilteredCount
                val coordTransformCount = outcome.coordTransformCount
                val trackerTracksCount = outcome.trackerTracksCount
                val uiReadsCount = outcome.uiReadsCount
                val localRoadResult = outcome.roadResult

                outcome.comprehensiveResult?.let { comprehensiveResult ->
                    _pathAnalysisResult.value = comprehensiveResult
                    comprehensiveResult.spokenAdvice?.let { advice ->
                        val isCritical = comprehensiveResult.verticalTransitions.any { it.requiresImmediateCaution } ||
                            comprehensiveResult.candidateDirections.firstOrNull()?.direction == DirectionChoice.STOP_AND_VERIFY
                        if (_isContinuousNarrationEnabled.value || isCritical) {
                            val priority = if (isCritical) TtsManager.Priority.CRITICAL else TtsManager.Priority.LOW
                            ttsManager.speak(advice, priority)
                        }
                    }
                }

                val localDuration = System.currentTimeMillis() - localStart
                val fusedSafety = pathSafetyAnalyzer.analyze(localRoadResult, _analysisResult.value, frameAgeMs = localDuration)

                if (localRoadResult.confidence >= 0.6f && localRoadResult.roadState != RoadState.UNKNOWN) {
                    _roadIntelligenceResult.value = localRoadResult.copy(pathSafety = fusedSafety)
                }


                _debugMetrics.update {
                    it.copy(
                        localAnalysisLatency = localDuration,
                        objectCount = uiReadsCount,
                        stageAFramesIn = stageAFramesCounter,
                        stageBDetectorInvocations = stageBInvocationsCounter,
                        stageCRawDetections = rawCount,
                        stageDAfterConfFilter = confFilteredCount,
                        stageEAfterCoordTransform = coordTransformCount,
                        stageFTrackerTracks = trackerTracksCount,
                        stageGUIReads = uiReadsCount
                    )
                }

                Log.d("[BS][PIPELINE]", "A=$stageAFramesCounter B=$stageBInvocationsCounter C=$rawCount D=$confFilteredCount E=$coordTransformCount F=$trackerTracksCount G=$uiReadsCount")

                // Only run background AI analysis if continuous narration is explicitly enabled.
                if (!_isContinuousNarrationEnabled.value) {
                    return@onEach
                }

                if (_sessionState.value != SessionState.AI_ACTIVE) {
                    framesSkippedCount++
                    Log.d("AI_REQUEST", "REJECTED_PAUSED")
                    return@onEach
                }

                val now = System.currentTimeMillis()
                if (now - lastAnalyzedTimestamp < 3500L) {
                    framesSkippedCount++
                    return@onEach
                }

                if (!isMeaningfulFrameChange(frame)) {
                    framesSkippedCount++
                    Log.d("AI_REQUEST", "SKIPPED_UNCHANGED_SCENE")
                    return@onEach
                }

                if (!isRequestInProgress.get()) {
                    if (requestGate.isInBackoff()) {
                        framesSkippedCount++
                        val remaining = requestGate.getBackoffRemainingMs()
                        if (remaining > 5000 && _analysisResult.value == null) {
                            _roadIntelligenceResult.value = null
                        }
                        return@onEach
                    }

                    if (requestGate.tryAcquire()) {
                        lastAnalyzedFrame = frame
                        lastAnalyzedTimestamp = now
                        analyzeFrame(frame, localRoadResult)
                    } else {
                        framesSkippedCount++
                    }
                }
            }
            .launchIn(viewModelScope)
    }

    private fun startNarrationLoop() {
        narrationLoopJob?.cancel()
        narrationLoopJob = viewModelScope.launch {
            while (true) {
                if (_isContinuousNarrationEnabled.value && !_isListening.value && !_isAnsweringQuery.value) {
                    val res = _analysisResult.value
                    val roadRes = _roadIntelligenceResult.value
                    val objects = objectTracker.trackedObjects.value
                    val currentTime = System.currentTimeMillis()
                    val cooldownMs = 3500L

                    if (currentTime - lastNarrationTime >= cooldownMs) {
                        // Priority 1: Gemini speech field (richest, already composed)
                        val geminiSpeech = res?.speech?.takeIf { it.isNotBlank() }
                            ?: res?.scene_summary?.takeIf { it.isNotBlank() }

                        val narrationText: String?
                        val source: String

                        if (geminiSpeech != null && shouldNarrateScene(geminiSpeech)) {
                            narrationText = geminiSpeech
                            source = "GEMINI"
                        } else if (objects.isNotEmpty()) {
                            // Priority 2: Speak ML Kit / tracker object names + positions
                            narrationText = buildLocalObjectNarration(objects)
                            source = "ML_KIT"
                        } else if (roadRes != null) {
                            // Priority 3: Fallback to local road state
                            val safety = roadRes.pathSafety.name.lowercase()
                            val road = roadRes.roadState.name.replace('_', ' ').lowercase()
                            narrationText = "Road is $road. Status is $safety."
                            source = "LOCAL_ROAD"
                        } else {
                            narrationText = null
                            source = "None"
                        }

                        if (narrationText != null) {
                            ttsManager.speak(narrationText, TtsManager.Priority.LOW)
                            lastNarratedScene = narrationText
                            lastNarrationTime = currentTime
                            _debugMetrics.update {
                                it.copy(
                                    lastNarrationText = narrationText.take(50),
                                    timeSinceLastNarration = "0s",
                                    narrationSource = source
                                )
                            }
                        }
                    }
                }
                delay(1000)
            }
        }
    }

    /**
     * Builds a natural-language narration sentence from the current tracked object list.
     * Only announces confirmed (hits >= 2) objects with meaningful labels.
     * Returns null when there is nothing worth narrating.
     */
    private fun buildLocalObjectNarration(objects: List<com.example.myapplication.model.DetectedObject>): String? {
        // Filter to non-generic labels; prefer high-path-risk objects first
        val meaningful = objects
            .filter { it.displayLabel.isNotBlank() && !it.displayLabel.equals("object", ignoreCase = true) }
            .sortedByDescending { if (it.pathRisk.equals("HIGH", ignoreCase = true)) 1 else 0 }

        if (meaningful.isEmpty()) {
            // If only generic "object" detections exist, say something minimal
            if (objects.isNotEmpty()) return "${objects.size} object${if (objects.size > 1) "s" else ""} detected ahead."
            return null
        }

        val parts = meaningful.take(3).map { obj ->
            val label = obj.displayLabel
            val positionSpeech = when (obj.position.uppercase()) {
                "LEFT" -> "on your left"
                "RIGHT" -> "on your right"
                else -> "ahead"
            }
            "$label $positionSpeech"
        }
        return parts.joinToString(". ") + "."
    }



    private fun observeSettingsChanges() {
        viewModelScope.launch {
            selectedLanguage.collect { language ->
                speechRecognizerManager.setLanguage(language.code)
                ttsManager.setLanguage(language)
            }
        }
        viewModelScope.launch {
            aiFps.collect { fps ->
                _frameProcessor.setMaxFps(fps)
            }
        }
    }

    private fun observeProcessorMetrics() {
        cameraFpsJob?.cancel()
        cameraFpsJob = _frameProcessor.cameraFps.onEach { fps ->
            _debugMetrics.update { it.copy(cameraFps = fps) }
            if (fps > 0) {
                _cameraState.value = CameraState.READY
            } else {
                _cameraState.value = CameraState.INITIALIZING
            }
        }.launchIn(viewModelScope)

        droppedFramesJob?.cancel()
        droppedFramesJob = _frameProcessor.droppedFrames.onEach { dropped ->
            _debugMetrics.update { it.copy(droppedFrames = dropped) }
        }.launchIn(viewModelScope)
    }

    private fun startMetricsUpdater() {
        viewModelScope.launch {
            while (true) {
                updateHardwareStatus()
                val geminiAnalyzer = visionAnalyzer as? com.example.myapplication.vision.GeminiVisionAnalyzer
                val elapsedSinceNarration = if (lastNarrationTime > 0) {
                    "${(System.currentTimeMillis() - lastNarrationTime) / 1000}s"
                } else "0s"
                
                objectTracker.purgeStale()
                _debugMetrics.update { it.copy(
                    objectCount = objectTracker.getTrackedCount(),
                    apiCallsThisMinute = requestGate.getRequestsInLastMinute(),
                    rateLimitCap = requestGate.getMaxRequestsPerMinute(),
                    activeKeysInfo = geminiAnalyzer?.keyManager?.getStatus() ?: "1/1",
                    cameraState = _cameraState.value,
                    aiState = _aiState.value,
                    micState = _micState.value,
                    networkState = _networkState.value,
                    timeSinceLastNarration = elapsedSinceNarration,
                    framesSkipped = framesSkippedCount,
                    ttsStatus = ttsManager.ttsState.value
                ) }

                val backoffMs = if (geminiAnalyzer != null) {
                    geminiAnalyzer.keyManager.getShortestCooldownRemainingMs()
                } else {
                    requestGate.getBackoffRemainingMs()
                }
                if (backoffMs > 0) {
                    val seconds = (backoffMs / 1000) + 1
                    _error.value = "AI PAUSED — RESUMING IN ${seconds}S"
                    _aiState.value = AiState.RATE_LIMITED
                    if (_analysisResult.value == null) {
                        _roadIntelligenceResult.value = null
                    }
                } else {
                    if (isRequestInProgress.get()) {
                        _error.value = "AI VISION • ANALYZING"
                        _aiState.value = AiState.ANALYZING
                    } else if (_isContinuousNarrationEnabled.value) {
                        _error.value = "AI VISION • ACTIVE"
                        _aiState.value = AiState.IDLE
                    } else {
                        _error.value = "AI VISION • READY"
                        _aiState.value = AiState.IDLE
                    }
                }

                delay(1000)
            }
        }
    }

    private fun updateHardwareStatus() {
        val connectivityManager = applicationContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val (networkStatus, networkState) = try {
            val capabilities = connectivityManager.getNetworkCapabilities(connectivityManager.activeNetwork)
            when {
                capabilities == null -> "Offline" to NetworkState.OFFLINE
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "WiFi" to NetworkState.WIFI
                capabilities.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "Cellular" to NetworkState.CELLULAR
                else -> "Connected" to NetworkState.UNKNOWN
            }
        } catch (e: Exception) {
            "Unknown" to NetworkState.UNKNOWN
        }

        _networkState.value = networkState

        val bluetoothStatus = try {
            val bm = applicationContext.getSystemService(Context.BLUETOOTH_SERVICE) as? android.bluetooth.BluetoothManager
            if (bm?.adapter?.isEnabled == true) "Enabled" else "Disabled"
        } catch (e: Exception) {
            "Unknown"
        }

        val isBt = audioDeviceManager.isBluetoothAudioConnected.value
        val audioOut = audioDeviceManager.audioOutputDevice.value

        _debugMetrics.update {
            it.copy(
                networkStatus = networkStatus,
                bluetoothStatus = bluetoothStatus,
                micStatus = if (_isListening.value) "Listening" else "Ready",
                audioOutputDevice = audioOut,
                isBluetoothConnected = isBt
            )
        }
    }

    private fun analyzeFrame(frame: ByteArray, precomputedRoadResult: RoadIntelligenceResult? = null) {
        if (_sessionState.value != SessionState.AI_ACTIVE) {
            Log.d("AI_REQUEST", "REJECTED_PAUSED")
            return
        }

        if (!isRequestInProgress.compareAndSet(false, true)) return

        _isAnalyzing.value = true
        _aiState.value = AiState.ANALYZING
        _roadIntelligenceResult.value = null

        viewModelScope.launch {
            try {
                val startTime = System.currentTimeMillis()
                Log.d("[AI_REQUEST]", "STARTED timestamp=$startTime")
                val localStart = System.currentTimeMillis()
                val localRoadResult = precomputedRoadResult ?: withContext(Dispatchers.Default) {
                    roadTrajectoryAnalyzer.analyze(frame)
                }
                val localDuration = System.currentTimeMillis() - localStart

                val result = visionAnalyzer.analyzeFrame(frame, language = selectedLanguage.value)
                val latency = System.currentTimeMillis() - startTime

                // Always update latency & local analysis latency regardless of success or failure
                _debugMetrics.update { it.copy(aiLatency = latency, localAnalysisLatency = localDuration) }

                aiFrameCount++
                val currentTime = System.currentTimeMillis()
                if (currentTime - lastAiFpsTimestamp >= 1000) {
                    val fps = (aiFrameCount * 1000f) / (currentTime - lastAiFpsTimestamp)
                    _debugMetrics.update { it.copy(aiFps = fps) }
                    aiFrameCount = 0
                    lastAiFpsTimestamp = currentTime
                }

                result.onSuccess { res ->
                    Log.d("[AI_RESPONSE]", "SUCCESS latency=${latency}ms scene='${res.scene.take(30)}...' objects=${res.objects.size}")
                    requestGate.recordSuccess()
                    _analysisResult.value = res
                    _aiState.value = AiState.SUCCESS
                    _error.value = null
                    objectTracker.update(res.objects)
                    updateAiSuccessTimestamp()
                    _debugMetrics.update { it.copy(lastAiError = "None") }

                    Log.d("[BS][VIEWMODEL]", "TRACKED_OBJECTS=${objectTracker.getTrackedCount()}")

                    val fusedSafety = pathSafetyAnalyzer.analyze(localRoadResult, res)

                    val finalRoadResult = if (res.roadIntelligence != null && res.roadIntelligence.roadState != RoadState.UNKNOWN) {
                        res.roadIntelligence.copy(pathSafety = fusedSafety)
                    } else if (localRoadResult.confidence >= 0.95f && localRoadResult.roadState != RoadState.UNKNOWN) {
                        localRoadResult.copy(pathSafety = fusedSafety)
                    } else {
                        null
                    }

                    _roadIntelligenceResult.value = finalRoadResult

                    _debugMetrics.update {
                        it.copy(
                            objectCount = objectTracker.getTrackedCount()
                        )
                    }

                    if (_isAnsweringQuery.value) return@onSuccess

                    val objectAlerts = eventDeduplicator.processObjects(res.objects)
                    var hasPriorityAlert = false

                    objectAlerts.forEach { (text, priority) ->
                        if (priority == TtsManager.Priority.CRITICAL || priority == TtsManager.Priority.HIGH) {
                            hasPriorityAlert = true
                            ttsManager.speak(text, priority)
                            _lastAlert.value = text
                        }
                    }

                    if (!hasPriorityAlert) {
                        objectAlerts.take(2).forEach { (text, priority) ->
                            ttsManager.speak(text, priority)
                            _lastAlert.value = text
                        }
                    }

                    val roadAlerts = alertManager.getAlerts(
                        roadResult = res.roadIntelligence ?: localRoadResult,
                        pathSafety = fusedSafety,
                        objects = res.objects
                    )
                    roadAlerts.forEach { (text, priority) ->
                        if (fusedSafety != PathSafety.SAFE) {
                            ttsManager.speak(text, priority)
                            _lastAlert.value = text
                        }
                    }

                }.onFailure { itErr ->
                    val errorMsg = itErr.message ?: "Analysis failed"
                    Log.e(TAG, "AI_REQUEST_FAILED latency=${latency}ms: $errorMsg")
                    Log.d("AI_REQUEST", "ERROR")

                    when {
                        itErr is com.google.ai.client.generativeai.type.QuotaExceededException || errorMsg.contains("429") -> {
                            Log.w(TAG, "AI_RATE_LIMITED: Quota exceeded")
                            val retryMs = extractRetryMs(errorMsg)
                            requestGate.recordQuotaError(retryMs)
                            _aiState.value = AiState.RATE_LIMITED
                            _debugMetrics.update { it.copy(lastAiError = "Rate limited (429)") }
                        }
                        errorMsg.contains("INVALID_RESPONSE") -> {
                            Log.e(TAG, "AI_INVALID_RESPONSE: Unable to parse response JSON")
                            requestGate.recordQuotaError(3000L)
                            _aiState.value = AiState.INVALID_RESPONSE
                            _debugMetrics.update { it.copy(lastAiError = "Invalid JSON response") }
                        }
                        errorMsg.contains("API_KEY_INVALID") || errorMsg.contains("missing or invalid") || errorMsg.contains("401") || errorMsg.contains("403") -> {
                            Log.e(TAG, "AI_AUTH_ERROR: $errorMsg")
                            requestGate.recordQuotaError(10000L)
                            _aiState.value = AiState.AUTH_ERROR
                            _error.value = "GEMINI API KEY MISSING OR INVALID"
                            _debugMetrics.update { it.copy(lastAiError = "Auth error (401/403)") }
                        }
                        errorMsg.contains("Unable to resolve host") || errorMsg.contains("timeout") || errorMsg.contains("connect") -> {
                            Log.e(TAG, "AI_NETWORK_ERROR: Connection failed")
                            requestGate.recordQuotaError(5000L)
                            _aiState.value = AiState.NETWORK_ERROR
                            _debugMetrics.update { it.copy(lastAiError = "Network error") }
                        }
                        else -> {
                            Log.e(TAG, "AI_SERVER_ERROR: Server returned failure [$errorMsg]")
                            requestGate.recordQuotaError(5000L)
                            _aiState.value = AiState.SERVER_ERROR
                            _debugMetrics.update { it.copy(lastAiError = errorMsg.take(40)) }
                        }
                    }

                    // Preserve local analysis fallback when server fails
                    val fusedSafety = pathSafetyAnalyzer.analyze(localRoadResult, null)
                    if (localRoadResult.confidence >= 0.95f && localRoadResult.roadState != RoadState.UNKNOWN) {
                        _roadIntelligenceResult.value = localRoadResult.copy(pathSafety = fusedSafety)
                    } else {
                        _roadIntelligenceResult.value = null
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "AI_REQUEST_EXCEPTION", e)
                _aiState.value = AiState.TEMPORARY_ERROR
            } finally {
                _isAnalyzing.value = false
                isRequestInProgress.set(false)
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
        } catch (e: Exception) {
            null
        }
    }

    private fun updateAiSuccessTimestamp() {
        _debugMetrics.update { it.copy(lastAiTimestamp = System.currentTimeMillis()) }
    }

    private val _isDebugModeEnabled = MutableStateFlow(false)
    val isDebugModeEnabled = _isDebugModeEnabled.asStateFlow()

    fun toggleDebugMode() {
        _isDebugModeEnabled.value = !_isDebugModeEnabled.value
    }

    fun toggleContinuousNarration() {
        _isContinuousNarrationEnabled.value = !_isContinuousNarrationEnabled.value
        if (_isContinuousNarrationEnabled.value) {
            lastNarratedScene = ""
            lastNarrationTime = 0L
            framesSkippedCount = 0
        } else {
            ttsManager.stop()
        }
    }

    private fun shouldNarrateScene(newScene: String): Boolean {
        if (lastNarratedScene.isEmpty()) return true
        val oldWords = lastNarratedScene.lowercase().split(" ").toSet()
        val newWords = newScene.lowercase().split(" ").toSet()
        if (newWords.isEmpty()) return false
        val commonWords = oldWords.intersect(newWords)
        val similarity = commonWords.size.toFloat() / newWords.size.toFloat()
        return similarity < 0.6f
    }

    fun describeEnvironment() {
        environmentEnquiryManager.describeEnvironment()
    }

    fun toggleSpeechRecognition() {
        if (_isListening.value) {
            speechRecognizerManager.stopListening()
            _isListening.value = false
        } else {
            speechRecognizerManager.startListening()
            _isListening.value = true
        }
    }

    fun askAboutEnvironment(query: String) {
        _isListening.value = false
        _isAnsweringQuery.value = true
        _lastAlert.value = "Asking: $query"
        environmentEnquiryManager.askAboutEnvironment(query)
    }

    fun openTtsSettings() {
        val intent = android.content.Intent()
        intent.action = "com.android.settings.TTS_SETTINGS"
        intent.flags = android.content.Intent.FLAG_ACTIVITY_NEW_TASK
        applicationContext.startActivity(intent)
    }

    fun updateLanguage(language: AppLanguage) {
        viewModelScope.launch {
            settingsManager.setLanguage(language)
        }
    }

    fun updateAiFps(fps: Float) {
        viewModelScope.launch {
            settingsManager.setAiFps(fps)
        }
    }

    override fun onCleared() {
        super.onCleared()
        ttsManager.destroy()
        speechRecognizerManager.destroy()
        audioDeviceManager.destroy()
        _frameProcessor.destroy()
        yoloTfliteDetector.close()
    }

    class Factory(
        private val cameraSystemManager: CameraSystemManager,
        private val frameProcessor: FrameProcessor,
        private val visionAnalyzer: VisionAnalyzer,
        private val settingsManager: SettingsManager,
        private val context: Context,
        private val requestGate: GeminiRequestGate = GeminiRequestGate(context = context.applicationContext)
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T {
            return MainViewModel(cameraSystemManager, frameProcessor, visionAnalyzer, settingsManager, context, requestGate) as T
        }
    }
}
