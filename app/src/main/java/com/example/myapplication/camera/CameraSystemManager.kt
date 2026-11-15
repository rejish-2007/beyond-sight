package com.example.myapplication.camera

import android.content.Context
import android.util.Log
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import kotlinx.coroutines.Job
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.lifecycleScope
import com.example.myapplication.UsbCameraManager
import com.example.myapplication.processor.FrameProcessor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class CameraSystemManager(
    private val context: Context,
    val usbCameraManager: UsbCameraManager,
    private val frameProcessor: FrameProcessor
) {
    private val TAG = "BEYOND_SIGHT_CAMERA"
    
    private val _activeSource = MutableStateFlow(CameraSource.PHONE)
    val activeSource: StateFlow<CameraSource> = _activeSource.asStateFlow()

    private var cameraProvider: ProcessCameraProvider? = null
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var lifecycleOwner: LifecycleOwner? = null
    private var previewView: PreviewView? = null
    private var usbStatusJob: Job? = null

    fun start(lifecycleOwner: LifecycleOwner) {
        Log.d(TAG, "CAMERA_INITIALIZATION_STARTED")
        this.lifecycleOwner = lifecycleOwner
        
        usbStatusJob?.cancel()
        usbStatusJob = lifecycleOwner.lifecycleScope.launch {
            usbCameraManager.connectionStatus.collect { status ->
                when (status) {
                    is UsbCameraManager.ConnectionStatus.Connected -> {
                        Log.d(TAG, "USB_CONNECTED")
                        status.camera.addPreviewDataCallBack(frameProcessor)
                        switchToSource(CameraSource.USB)
                    }
                    is UsbCameraManager.ConnectionStatus.Disconnected,
                    is UsbCameraManager.ConnectionStatus.Error -> {
                        Log.d(TAG, "USB_CAMERA_DISCONNECTED_OR_ERROR: $status")
                        switchToSource(CameraSource.PHONE)
                    }
                    else -> {}
                }
            }
        }

        usbCameraManager.init()
        
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            try {
                cameraProvider = cameraProviderFuture.get()
                Log.d(TAG, "CAMERA_INITIALIZATION_SUCCESS")
                updateCameraPipeline()
            } catch (e: Exception) {
                Log.e(TAG, "CAMERA_INITIALIZATION_FAILED", e)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun setPreviewView(view: PreviewView) {
        if (this.previewView === view) return
        
        Log.d(TAG, "CAMERA_PREVIEW_ATTACHED")
        this.previewView = view
        // Re-bind whenever surface is ready to ensure no gray screen
        updateCameraPipeline()
    }

    private fun updateCameraPipeline() {
        val owner = lifecycleOwner ?: return
        val provider = cameraProvider ?: return
        
        Log.d(TAG, "Updating camera pipeline for source: ${_activeSource.value}")
        provider.unbindAll()
        
        if (_activeSource.value == CameraSource.PHONE) {
            startPhoneCamera(owner, provider)
        }
    }

    private fun startPhoneCamera(owner: LifecycleOwner, provider: ProcessCameraProvider) {
        val resolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .build()

        val preview = Preview.Builder()
            .setResolutionSelector(resolutionSelector)
            .build()
            .also {
                it.setSurfaceProvider(previewView?.surfaceProvider)
            }

        val imageAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .build()

        imageAnalysis.setAnalyzer(cameraExecutor) { image ->
            // Log.v(TAG, "CAMERA_FRAME_AVAILABLE") // Too noisy for debug
            frameProcessor.onCameraXFrame(image)
        }

        try {
            provider.bindToLifecycle(
                owner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                imageAnalysis
            )
            Log.d(TAG, "Use cases bound to lifecycle")
        } catch (e: Exception) {
            Log.e(TAG, "Use case binding failed", e)
        }
    }

    private fun switchToSource(source: CameraSource) {
        if (_activeSource.value != source) {
            Log.d(TAG, "CAMERA_SOURCE_CHANGED: $source")
            _activeSource.value = source
            updateCameraPipeline()
        }
    }

    fun destroy() {
        usbStatusJob?.cancel()
        usbStatusJob = null
        cameraExecutor.shutdown()
        usbCameraManager.destroy()
        cameraProvider?.unbindAll()
    }
}
