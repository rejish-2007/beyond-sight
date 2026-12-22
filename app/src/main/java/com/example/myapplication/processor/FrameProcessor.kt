package com.example.myapplication.processor

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import com.jiangdg.ausbc.callback.IPreviewDataCallBack
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * Holds a single throttled camera frame for local vision analysis (bitmap reused without
 * JPEG re-decoding) alongside the encoded JPEG payload for cloud Gemini requests.
 * Ownership of [bitmap] transfers to the single consumer of [FrameProcessor.localFrames].
 */
data class ProcessedFrame(
    val bitmap: Bitmap,
    val jpegBytes: ByteArray,
    val timestampMs: Long
)

class FrameProcessor(
    private var maxFps: Float = 2f,
    private val targetWidth: Int = 1024
) : IPreviewDataCallBack {

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private var lastProcessTime = 0L
    private var intervalMs = (1000 / maxFps).toLong()

    fun setMaxFps(fps: Float) {
        maxFps = fps
        intervalMs = (1000 / maxFps).toLong()
    }

    private val _latestFrame = MutableStateFlow<ByteArray?>(null)
    val latestFrame = _latestFrame.asStateFlow()

    // Single-consumer conflated channel avoids redundant JPEG decode for local ML Kit/YOLO inference.
    private val _localFrames = Channel<ProcessedFrame>(
        capacity = Channel.CONFLATED,
        onUndeliveredElement = { dropped ->
            if (!dropped.bitmap.isRecycled) {
                dropped.bitmap.recycle()
            }
        }
    )
    val localFrames = _localFrames.receiveAsFlow()

    // Metrics tracking
    private var frameCount = 0
    private var lastFpsTimestamp = 0L
    private val _cameraFps = MutableStateFlow(0f)
    val cameraFps = _cameraFps.asStateFlow()

    private val _droppedFrames = MutableStateFlow(0)
    val droppedFrames = _droppedFrames.asStateFlow()

    override fun onPreviewData(
        data: ByteArray?,
        width: Int,
        height: Int,
        format: IPreviewDataCallBack.DataFormat
    ) {
        if (data == null) return

        // Track raw camera FPS
        frameCount++
        val currentTime = System.currentTimeMillis()
        if (currentTime - lastFpsTimestamp >= 1000) {
            _cameraFps.value = (frameCount * 1000f) / (currentTime - lastFpsTimestamp)
            frameCount = 0
            lastFpsTimestamp = currentTime
        }

        if (currentTime - lastProcessTime < intervalMs) {
            _droppedFrames.value++
            return
        }
        lastProcessTime = currentTime

        scope.launch {
            processFrame(data, width, height, format)
        }
    }

    fun onCameraXFrame(image: ImageProxy) {
        // Track raw camera FPS before throttling or pixel conversion.
        frameCount++
        val currentTime = System.currentTimeMillis()
        if (currentTime - lastFpsTimestamp >= 1000) {
            _cameraFps.value = (frameCount * 1000f) / (currentTime - lastFpsTimestamp)
            frameCount = 0
            lastFpsTimestamp = currentTime
        }

        // Throttle BEFORE YUV conversion to avoid encoding/decoding ~28 discarded frames/sec.
        if (currentTime - lastProcessTime < intervalMs) {
            _droppedFrames.value++
            image.close()
            return
        }
        lastProcessTime = currentTime

        val bitmap = try {
            imageProxyToBitmap(image)
        } catch (e: Exception) {
            null
        } finally {
            image.close()
        }

        if (bitmap == null) return

        scope.launch {
            publishProcessedBitmap(bitmap, currentTime)
        }
    }

    private fun publishProcessedBitmap(bitmap: Bitmap, timestampMs: Long) {
        val resizedBitmap = resizeBitmap(bitmap)
        if (bitmap != resizedBitmap && !bitmap.isRecycled) {
            bitmap.recycle()
        }

        val jpegData = bitmapToJpeg(resizedBitmap)
        _latestFrame.value = jpegData

        val sendResult = _localFrames.trySend(ProcessedFrame(resizedBitmap, jpegData, timestampMs))
        if (sendResult.isFailure && !resizedBitmap.isRecycled) {
            resizedBitmap.recycle()
        }
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        val width = image.width
        val height = image.height
        val nv21 = yuv420ToNv21(image)

        return try {
            val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
            val out = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, width, height), 90, out)
            val imageBytes = out.toByteArray()
            val bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
            
            if (image.imageInfo.rotationDegrees != 0) {
                val matrix = Matrix()
                matrix.postRotate(image.imageInfo.rotationDegrees.toFloat())
                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                bitmap.recycle()
                rotated
            } else {
                bitmap
            }
        } catch (e: Exception) {
            null
        }
    }

    private fun yuv420ToNv21(image: ImageProxy): ByteArray {
        val width = image.width
        val height = image.height
        val yStride = image.planes[0].rowStride
        val uvStride = image.planes[1].rowStride
        val uvPixelStride = image.planes[1].pixelStride

        val nv21 = ByteArray(width * height * 3 / 2)
        val yBuffer = image.planes[0].buffer
        val vBuffer = image.planes[2].buffer
        val uBuffer = image.planes[1].buffer

        var pos = 0
        if (yStride == width) {
            yBuffer.get(nv21, 0, width * height)
            pos = width * height
        } else {
            for (row in 0 until height) {
                yBuffer.position(row * yStride)
                yBuffer.get(nv21, pos, width)
                pos += width
            }
        }

        for (row in 0 until height / 2) {
            for (col in 0 until width / 2) {
                val vIndex = row * uvStride + col * uvPixelStride
                val uIndex = row * uvStride + col * uvPixelStride
                nv21[pos++] = vBuffer.get(vIndex)
                nv21[pos++] = uBuffer.get(uIndex)
            }
        }
        return nv21
    }

    private fun processFrame(
        data: ByteArray,
        width: Int,
        height: Int,
        format: IPreviewDataCallBack.DataFormat
    ) {
        val bitmap = when (format) {
            IPreviewDataCallBack.DataFormat.NV21 -> nv21ToBitmap(data, width, height)
            IPreviewDataCallBack.DataFormat.RGBA -> rgbaToBitmap(data, width, height)
        } ?: return

        publishProcessedBitmap(bitmap, System.currentTimeMillis())
    }

    private fun nv21ToBitmap(data: ByteArray, width: Int, height: Int): Bitmap? {
        return try {
            val yuvImage = YuvImage(data, ImageFormat.NV21, width, height, null)
            val out = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, width, height), 90, out)
            val imageBytes = out.toByteArray()
            BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        } catch (e: Exception) {
            null
        }
    }

    private fun rgbaToBitmap(data: ByteArray, width: Int, height: Int): Bitmap? {
        return try {
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(data))
            bitmap
        } catch (e: Exception) {
            null
        }
    }

    private fun resizeBitmap(bitmap: Bitmap): Bitmap {
        val width = bitmap.width
        val height = bitmap.height
        val scale = if (width > height) {
            targetWidth.toFloat() / width
        } else {
            targetWidth.toFloat() / height
        }
        
        if (scale >= 1f) return bitmap
        
        val newWidth = (width * scale).toInt()
        val newHeight = (height * scale).toInt()
        return Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)
    }

    private fun bitmapToJpeg(bitmap: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 80, out)
        return out.toByteArray()
    }

    fun destroy() {
        scope.coroutineContext[kotlinx.coroutines.Job]?.cancel()
        _localFrames.cancel()
    }
}