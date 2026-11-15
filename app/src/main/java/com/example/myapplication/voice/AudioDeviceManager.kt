package com.example.myapplication.voice

import android.content.Context
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.util.Log
import com.example.myapplication.model.MicrophoneSource
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

class AudioDeviceManager(context: Context) {
    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val _microphoneSource = MutableStateFlow(MicrophoneSource.PHONE)
    val microphoneSource = _microphoneSource.asStateFlow()

    private val _isBluetoothAudioConnected = MutableStateFlow(false)
    val isBluetoothAudioConnected = _isBluetoothAudioConnected.asStateFlow()

    private val _audioOutputDevice = MutableStateFlow("Phone Speaker")
    val audioOutputDevice = _audioOutputDevice.asStateFlow()

    private val audioDeviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) {
            updateAudioDevices()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) {
            updateAudioDevices()
        }
    }

    init {
        audioManager.registerAudioDeviceCallback(audioDeviceCallback, null)
        updateAudioDevices()
    }

    private fun updateAudioDevices() {
        try {
            // 1. Check microphone inputs
            val inputDevices = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
            var hasExternalMic = false

            for (device in inputDevices) {
                if (device.isSource) {
                    when (device.type) {
                        AudioDeviceInfo.TYPE_WIRED_HEADSET,
                        AudioDeviceInfo.TYPE_USB_DEVICE,
                        AudioDeviceInfo.TYPE_USB_HEADSET,
                        AudioDeviceInfo.TYPE_BLUETOOTH_SCO -> {
                            hasExternalMic = true
                            Log.d("AudioDeviceManager", "External mic detected: ${device.productName} type: ${device.type}")
                            break
                        }
                    }
                }
            }
            _microphoneSource.value = if (hasExternalMic) MicrophoneSource.EXTERNAL else MicrophoneSource.PHONE

            // 2. Check audio outputs (Bluetooth earbuds, wired headset, USB audio, speaker)
            val outputDevices = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            var hasBluetoothOutput = false
            var activeOutput = "Phone Speaker"

            for (device in outputDevices) {
                if (device.isSink) {
                    when (device.type) {
                        AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
                        AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
                        AudioDeviceInfo.TYPE_BLE_HEADSET,
                        AudioDeviceInfo.TYPE_BLE_SPEAKER -> {
                            hasBluetoothOutput = true
                            activeOutput = "Bluetooth: ${device.productName}"
                            break
                        }
                        AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
                        AudioDeviceInfo.TYPE_WIRED_HEADSET -> {
                            activeOutput = "Wired Headset"
                        }
                        AudioDeviceInfo.TYPE_USB_DEVICE,
                        AudioDeviceInfo.TYPE_USB_HEADSET -> {
                            activeOutput = "USB Audio"
                        }
                    }
                }
            }

            _isBluetoothAudioConnected.value = hasBluetoothOutput
            _audioOutputDevice.value = activeOutput
            Log.d("AudioDeviceManager", "Audio routing updated: output=$activeOutput bluetooth=$hasBluetoothOutput mic=${_microphoneSource.value}")
        } catch (e: Exception) {
            Log.e("AudioDeviceManager", "Error querying audio devices", e)
            _microphoneSource.value = MicrophoneSource.PHONE
            _isBluetoothAudioConnected.value = false
            _audioOutputDevice.value = "Phone Speaker"
        }
    }

    fun destroy() {
        audioManager.unregisterAudioDeviceCallback(audioDeviceCallback)
    }
}
