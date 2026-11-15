# Implementation Plan - Gemini 2.5 Flash-Lite & Deterministic AI Session Controller

Update the existing Android application to use `gemini-2.5-flash-lite` and enforce a deterministic session controller (`AI_ACTIVE` for 180s, `AI_PAUSED` for 50s repeatedly), while ensuring single-request concurrency and robust logging (`AI_GEMINI`, `AI_TIMING`, `AI_REQUEST`).

## User Review Required

> [!IMPORTANT]
> - Model name changed to `gemini-2.5-flash-lite` across configuration and client initialization.
> - Authoritative session controller added with `AI_ACTIVE_DURATION_MS = 180_000L` and `AI_PAUSE_DURATION_MS = 50_000L` using `SystemClock.elapsedRealtime()`.
> - Frame submission is gated by both the rate limiter/backoff and the new session state (`AI_ACTIVE` vs `AI_PAUSED`). Camera/USB/Microphone are kept alive during `AI_PAUSED`.

## Proposed Changes

### Vision & Configuration
#### [MODIFY] [GeminiKeyManager.kt](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/vision/GeminiKeyManager.kt)
- Update model name from `"gemini-3.6-flash"` to `"gemini-2.5-flash-lite"`.
- Centralize model identifier.

### View Model & Session Controller
#### [MODIFY] [MainViewModel.kt](file:///C:/Users/Rejish/AndroidStudioProjects/MyApplication/app/src/main/java/com/example/myapplication/MainViewModel.kt)
- Implement authoritative session controller state machine (`AI_ACTIVE` (180s) $\leftrightarrow$ `AI_PAUSED` (50s)) using `SystemClock.elapsedRealtime()`.
- Expose session state in debug metrics / UI.
- Gate frame submissions so that during `AI_PAUSED` or when a request is active, new Gemini requests are rejected.
- Add required log events (`AI_GEMINI`, `AI_TIMING`, `AI_REQUEST`).

## Verification Plan

### Automated Tests
- Run Gradle build to verify compilation.

### Manual Verification
- Deploy app and observe Logcat for `AI_GEMINI`, `AI_TIMING`, and `AI_REQUEST` logs across 180s active / 50s paused cycles.
