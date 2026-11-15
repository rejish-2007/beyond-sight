# Walkthrough - Automatic Phone/USB Camera Switching

Implemented a robust camera management system that automatically switches between the phone's built-in camera and an external USB camera.

## Changes Made

### 1. Camera Orchestration
Created `CameraSystemManager` to centralize camera logic:
- **Default Source**: Phone Camera (CameraX).
- **Auto-Switching**: Listens for USB connection events. When a USB camera is attached, it unbinds CameraX and switches to the USB pipeline. When detached, it immediately restores the CameraX pipeline.
- **Unified Sink**: Both cameras feed into the same `FrameProcessor`, ensuring AI analysis is source-agnostic.

### 2. Frame Processing Enhancements
Updated `FrameProcessor` to handle `ImageProxy` frames from CameraX:
- Implemented `yuv420ToNv21` with full stride and padding support to ensure correct image reconstruction on all devices.
- Maintained consistent FPS and latency tracking across both camera types.

### 3. UI/UX Improvements
Updated the main dashboard:
- **Dynamic Preview**: The preview window now switches between `PreviewView` (Phone) and `AspectRatioTextureView` (USB) seamlessly.
- **Source Indicator**: Added a clear status badge: "CAMERA: Phone Camera" or "CAMERA: USB Camera".

## Verification Results

### Automated Tests
- `assembleDebug`: SUCCESS
- `testDebugUnitTest`: 1 Passed (Example tests)

### Manual Verification Steps (Expected)
1. App starts with Phone Camera active.
2. Plug in USB Camera -> UI shows "CAMERA: USB Camera" and preview switches.
3. Unplug USB Camera -> UI shows "CAMERA: Phone Camera" and preview switches back.
