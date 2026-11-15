package com.example.myapplication.model

enum class AppMode {
    SEE,
    HEAR,
    TRANSLATE
}

enum class CameraState {
    DISCONNECTED,
    PERMISSION_REQUIRED,
    INITIALIZING,
    READY,
    ERROR,
    STOPPING
}

enum class AiState {
    IDLE,
    ANALYZING,
    PROCESSING,
    SUCCESS,
    COOLDOWN,
    RATE_LIMITED,
    NETWORK_ERROR,
    AUTH_ERROR,
    SERVER_ERROR,
    INVALID_RESPONSE,
    TEMPORARY_ERROR,
    ERROR,
    STOPPED
}

enum class MicrophoneState {
    DISCONNECTED,
    INITIALIZING,
    READY,
    LISTENING,
    ERROR
}

enum class NetworkState {
    OFFLINE,
    CELLULAR,
    WIFI,
    UNKNOWN
}

enum class UsbCameraState {
    NOT_CONNECTED,
    CONNECTED,
    PERMISSION_REQUIRED,
    READY,
    ERROR
}
