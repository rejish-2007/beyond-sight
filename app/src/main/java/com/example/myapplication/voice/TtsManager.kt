package com.example.myapplication.voice

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import com.example.myapplication.model.AppLanguage
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.Locale

class TtsManager(context: Context) : TextToSpeech.OnInitListener {
    enum class Priority {
        CRITICAL, HIGH, MEDIUM, LOW
    }

    enum class LanguageStatus {
        UNKNOWN, SUPPORTED, UNSUPPORTED
    }

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    private var audioFocusRequest: AudioFocusRequest? = null

    private var tts: TextToSpeech? = TextToSpeech(context, this)
    private var isReady = false

    private val _languageStatus = MutableStateFlow(LanguageStatus.UNKNOWN)
    val languageStatus = _languageStatus.asStateFlow()

    private val _ttsState = MutableStateFlow("Initializing")
    val ttsState = _ttsState.asStateFlow()

    private var pendingLanguage: AppLanguage? = null
    private var lastSpokenText: String = ""
    private var lastSpokenTimestamp: Long = 0L

    companion object {
        private const val TAG = "TtsManager"
        private const val DEDUP_WINDOW_MS = 2500L
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            isReady = true
            _ttsState.value = "Ready"
            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    _ttsState.value = "Speaking"
                    requestAudioFocus()
                }

                override fun onDone(utteranceId: String?) {
                    _ttsState.value = "Ready"
                    abandonAudioFocus()
                }

                @Deprecated("Deprecated in Java", ReplaceWith("onError(utteranceId, -1)"))
                override fun onError(utteranceId: String?) {
                    _ttsState.value = "Error"
                    abandonAudioFocus()
                    Log.e(TAG, "TTS Utterance error for: $utteranceId")
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    _ttsState.value = "Error"
                    abandonAudioFocus()
                    Log.e(TAG, "TTS Utterance error code $errorCode for: $utteranceId")
                }
            })
            pendingLanguage?.let { setLanguage(it) } ?: setLanguage(AppLanguage.ENGLISH)
        } else {
            Log.e(TAG, "TTS Initialization failed with code: $status")
            _ttsState.value = "Error"
        }
    }

    private fun requestAudioFocus() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                if (audioFocusRequest == null) {
                    val attributes = AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()

                    audioFocusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                        .setAudioAttributes(attributes)
                        .setAcceptsDelayedFocusGain(false)
                        .build()
                }
                audioFocusRequest?.let { audioManager?.requestAudioFocus(it) }
            } else {
                @Suppress("DEPRECATION")
                audioManager?.requestAudioFocus(
                    null,
                    AudioManager.STREAM_NOTIFICATION,
                    AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK
                )
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to request audio focus: ${e.message}")
        }
    }

    private fun abandonAudioFocus() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                audioFocusRequest?.let { audioManager?.abandonAudioFocusRequest(it) }
            } else {
                @Suppress("DEPRECATION")
                audioManager?.abandonAudioFocus(null)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to abandon audio focus: ${e.message}")
        }
    }

    fun setLanguage(language: AppLanguage) {
        if (!isReady) {
            pendingLanguage = language
            return
        }

        val locale = Locale.forLanguageTag(language.code)
        val result = tts?.setLanguage(locale)
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            Log.e(TAG, "Language ${language.code} not supported by installed TTS engine")
            _languageStatus.value = LanguageStatus.UNSUPPORTED
        } else {
            _languageStatus.value = LanguageStatus.SUPPORTED
        }
    }

    fun speak(text: String, priority: Priority = Priority.LOW) {
        val trimmed = text.trim()
        if (!isReady || trimmed.isEmpty()) return

        val now = System.currentTimeMillis()
        // Deduplication: suppress identical phrase within DEDUP_WINDOW_MS unless CRITICAL/HIGH
        if (priority != Priority.CRITICAL && priority != Priority.HIGH) {
            if (trimmed == lastSpokenText && (now - lastSpokenTimestamp) < DEDUP_WINDOW_MS) {
                Log.d(TAG, "DEDUP_SUPPRESSED: '$trimmed'")
                return
            }
        }

        lastSpokenText = trimmed
        lastSpokenTimestamp = now

        val queueMode = if (priority == Priority.CRITICAL || priority == Priority.HIGH) {
            TextToSpeech.QUEUE_FLUSH
        } else {
            TextToSpeech.QUEUE_ADD
        }

        tts?.speak(trimmed, queueMode, null, trimmed.hashCode().toString())
    }

    fun stop() {
        tts?.stop()
        abandonAudioFocus()
        _ttsState.value = "Ready"
    }

    fun destroy() {
        stop()
        tts?.shutdown()
        tts = null
        isReady = false
    }
}
