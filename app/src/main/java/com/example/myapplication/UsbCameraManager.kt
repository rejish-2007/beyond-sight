package com.example.myapplication

import android.content.Context
import android.hardware.usb.UsbDevice
import android.util.Log
import com.jiangdg.ausbc.MultiCameraClient
import com.jiangdg.ausbc.callback.IDeviceConnectCallBack
import com.jiangdg.ausbc.callback.ICameraStateCallBack
import com.jiangdg.ausbc.camera.CameraUVC
import com.jiangdg.ausbc.camera.bean.CameraRequest
import com.jiangdg.usb.USBMonitor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class UsbCameraManager(private val context: Context) {
    private var cameraClient: MultiCameraClient? = null
    private val cameras = mutableMapOf<UsbDevice, CameraUVC>()
    
    private val _connectionStatus = MutableStateFlow<ConnectionStatus>(ConnectionStatus.Disconnected)
    val connectionStatus: StateFlow<ConnectionStatus> = _connectionStatus.asStateFlow()

    sealed class ConnectionStatus {
        object Disconnected : ConnectionStatus()
        object Connecting : ConnectionStatus()
        data class Connected(val camera: MultiCameraClient.ICamera) : ConnectionStatus()
        data class Error(val message: String) : ConnectionStatus()
    }

    fun init() {
        if (cameraClient != null) return
        
        cameraClient = MultiCameraClient(context, object : IDeviceConnectCallBack {
            override fun onAttachDev(device: UsbDevice?) {
                Log.d(TAG, "onAttachDev: ${device?.deviceName}")
                device?.let {
                    _connectionStatus.value = ConnectionStatus.Connecting
                    cameraClient?.requestPermission(it)
                }
            }

            override fun onDetachDec(device: UsbDevice?) {
                Log.d(TAG, "onDetachDec: ${device?.deviceName}")
                device?.let {
                    cameras.remove(it)?.closeCamera()
                }
                if (cameras.isEmpty()) {
                    _connectionStatus.value = ConnectionStatus.Disconnected
                }
            }

            override fun onConnectDev(device: UsbDevice?, ctrlBlock: USBMonitor.UsbControlBlock?) {
                Log.d(TAG, "onConnectDev: ${device?.deviceName}")
                device?.let { usbDevice ->
                    val camera = CameraUVC(context, usbDevice)
                    camera.setUsbControlBlock(ctrlBlock)
                    cameras[usbDevice] = camera
                    openCamera(camera)
                }
            }

            override fun onDisConnectDec(device: UsbDevice?, ctrlBlock: USBMonitor.UsbControlBlock?) {
                Log.d(TAG, "onDisConnectDec: ${device?.deviceName}")
                device?.let {
                    cameras.remove(it)?.closeCamera()
                }
                if (cameras.isEmpty()) {
                    _connectionStatus.value = ConnectionStatus.Disconnected
                }
            }

            override fun onCancelDev(device: UsbDevice?) {
                Log.d(TAG, "onCancelDev: ${device?.deviceName}")
            }
        })
        cameraClient?.register()
    }

    private fun openCamera(camera: CameraUVC) {
        val request = CameraRequest.Builder()
            .setPreviewWidth(640)
            .setPreviewHeight(480)
            .setRenderMode(CameraRequest.RenderMode.OPENGL)
            .create()
        
        camera.setCameraStateCallBack(object : ICameraStateCallBack {
            override fun onCameraState(
                self: MultiCameraClient.ICamera,
                code: ICameraStateCallBack.State,
                msg: String?
            ) {
                Log.d(TAG, "onCameraState: $code, $msg")
                when (code) {
                    ICameraStateCallBack.State.OPENED -> {
                        _connectionStatus.value = ConnectionStatus.Connected(self)
                    }
                    ICameraStateCallBack.State.CLOSED -> {
                        if (cameras.isEmpty()) {
                            _connectionStatus.value = ConnectionStatus.Disconnected
                        }
                    }
                    ICameraStateCallBack.State.ERROR -> {
                        _connectionStatus.value = ConnectionStatus.Error(msg ?: "Unknown error")
                    }
                }
            }
        })
        // camera.openCamera takes Any? for cameraView, we will pass null here and attach it later in Compose
        camera.openCamera(null, request)
    }

    fun destroy() {
        cameras.values.forEach { it.closeCamera() }
        cameras.clear()
        cameraClient?.unRegister()
        cameraClient?.destroy()
        cameraClient = null
        _connectionStatus.value = ConnectionStatus.Disconnected
    }

    companion object {
        private const val TAG = "UsbCameraManager"
    }
}
