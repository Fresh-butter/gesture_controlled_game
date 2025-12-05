# Hand Gesture Game - Inference Backend Analysis

This directory contains logcat outputs from running the hand gesture racing game with different inference backends. The app uses a 3-model pipeline: **Hand Detector** → **Hand Landmarker** → **Gesture Classifier**.

## Logcat Capture Commands

### Mode 0 - MediaPipe CPU
```bash
adb logcat -v time HandGestureGame:D MediaPipe:D tflite:D TfLiteGpuDelegate:D *:S > mode_0_cpu.log
```

### Mode 1 - MediaPipe GPU
```bash
adb logcat -v time HandGestureGame:D MediaPipe:D tflite:D TfLiteGpuDelegate:D GPU:D *:S > mode_1_gpu.log
```

### Mode 2 - MediaPipe NPU (NNAPI)
```bash
adb logcat -v time HandGestureGame:D MediaPipe:D tflite:D NNAPI:D NeuralNetworks:D *:S > mode_2_npu.log
```

### Mode 3 - QNN HTP
```bash
adb logcat -v time HandGestureGame:D QNN:D Hexagon:D HTP:D QnnDelegate:D SNPE:D *:S > mode_3_qnn.log
```

---

## Analysis Results

### 📊 Complete Per-Model Breakdown

| Mode | Model | Compute Unit | Nodes | Status | Notes |
|------|-------|--------------|-------|--------|-------|
| **Mode 0** | Gesture Classifier | CPU (XNNPACK) | 4/4 | ✅ Working | Small model, CPU optimal |
| | Hand Detector | CPU (XNNPACK) | 272/272 | ✅ Working | Full CPU delegation |
| | Hand Landmarker | CPU (XNNPACK) | 165/165 | ✅ Working | Full CPU delegation |
| **Mode 1** | Gesture Classifier | CPU (XNNPACK) | 4/4 | ⚠️ CPU Only | Not configured for GPU |
| | Hand Detector | GPU (Fallback) | 272/272 | ⚠️ Partial, GPU | OpenCL failed, using ICD loader |
| | Hand Landmarker | GPU (Fallback) | 165/165 | ⚠️ Partial, GPU | OpenCL failed, using ICD loader |
| **Mode 2** | Gesture Classifier | CPU (XNNPACK) | 4/4 | ⚠️ CPU Only | Not configured for NNAPI |
| | Hand Detector | CPU (XNNPACK) | 272/272 | ⚠️ Partial, CPU | NNAPI unavailable, fell back to CPU |
| | Hand Landmarker | CPU (XNNPACK) | 165/165 | ⚠️ Partial, CPU | NNAPI unavailable, fell back to CPU |
| **Mode 3** | Gesture Classifier | CPU (XNNPACK) | 4/4 | ⚠️ CPU Only | Not delegated to QNN |
| | Hand Detector | Hexagon NPU (HTP) | All | ✅ Working | Full NPU acceleration (7.07 MB) |
| | Hand Landmarker | Hexagon NPU (HTP) | All | ✅ Working | Full NPU acceleration (8.07 MB) |

---

## 🎯 Key Findings

### Mode 0 - MediaPipe CPU 
- **All models:** Running on CPU with XNNPACK optimization
- **Performance:** Baseline performance, fully optimized CPU execution
- **Reliability:** 100% working, no issues
- **Use case:** Fallback option, development/debugging

### Mode 1 - MediaPipe GPU 
- **Gesture Classifier:** CPU (XNNPACK) - not configured for GPU
- **Hand Detector & Landmarker:** GPU via fallback mechanism
- **Fallback:** Using ICD loader (likely Vulkan backend)
- **Status:** Partially working - GPU acceleration active but through non-standard path
- **Performance:** Should be faster than CPU despite OpenCL issues

### Mode 2 - MediaPipe NPU (NNAPI)
- **All models:** Fell back to CPU (XNNPACK)
- **Performance:** Identical to Mode 0 (pure CPU)

### Mode 3 - QNN HTP (Hexagon NPU) ✅
- **Gesture Classifier:** CPU (XNNPACK) - small model, intentionally kept on CPU
- **Hand Detector:** Hexagon NPU (HTP) - full hardware acceleration
- **Hand Landmarker:** Hexagon NPU (HTP) - full hardware acceleration
- **Init time:** ~650ms (detector) + ~430ms (landmarker) = ~1.08s total
- **Status:** TRUE hardware NPU acceleration via Qualcomm QNN
- **Performance:** Best option for inference speed and power efficiency




### Notes:
- Gesture Classifier (4 nodes) runs on CPU in all modes - too small to benefit from GPU/NPU overhead
---

## Device Information
- **Test Date:** December 3, 2025
- **Models Used:**
  - `hand_landmarker.task` (MediaPipe bundle for Modes 0-2)
  - `mediapipe_hand-handdetector.tflite` (QNN - 7.07 MB)
  - `mediapipe_hand-handlandmarkdetector.tflite` (QNN - 8.07 MB)
  - `gesture.tflite` (Gesture classifier - runs on CPU in all modes)