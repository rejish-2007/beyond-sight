# Implementation Plan - Automatic Phone/USB Camera Switching

Implement a seamless switching mechanism between the phone's built-in camera and an external USB camera when connected via UVC.

## Proposed Changes

### Camera Management Component

#### [NEW] [CameraSource](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/camera/CameraSource.kt)
- Define `CameraSource` enum with `PHONE` and `USB` variants.

#### [NEW] [CameraSystemManager](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/camera/CameraSystemManager.kt)
- Orchestrates CameraX (Phone) and UsbCameraManager (USB).
- Initialized with Phone Camera as default.
- Monitors USB connection status from `UsbCameraManager`.
- Automatically switches pipelines when USB is attached/detached.
- Ensures `FrameProcessor` is correctly attached to the active source.

### Processing Component

#### [MODIFY] [FrameProcessor](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/processor/FrameProcessor.kt)
- Added `onCameraXFrame` to handle `ImageProxy` from CameraX.
- Implemented `yuv420ToNv21` for robust YUV conversion including stride handling.

### UI & ViewModel

#### [MODIFY] [MainViewModel](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/MainViewModel.kt)
- Replaced `UsbCameraManager` with `CameraSystemManager`.
- Exposes `activeSource` for UI updates.
- Simplified camera observation as management is now centralized.

#### [MODIFY] [MainActivity](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/MainActivity.kt)
- Initializes `CameraSystemManager` and passes it to the ViewModel.
- Updated `CameraAndAnalysisSection` to switch between `CameraPreview` (USB) and `PhoneCameraPreview` (CameraX).
- Added "CAMERA: Source" badge to the preview overlay.

## Verification Plan

### Automated Tests
- Build the project: `./gradlew assembleDebug`
- Run unit tests: `./gradlew testDebugUnitTest`

### Manual Verification
1. Launch app -> Observe Phone Camera starting by default.
2. Connect USB Camera -> Observe automatic switch to USB Camera (Badge updates to "CAMERA: USB Camera").
3. Disconnect USB Camera -> Observe automatic switch back to Phone Camera (Badge updates to "CAMERA: Phone Camera").
4. Verify AI analysis continues to work on both sources.
