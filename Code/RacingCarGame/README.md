# 🚗 Racing Car Game - Gesture Control

A gesture-controlled racing game for Android that uses hand tracking with MediaPipe and Qualcomm QNN acceleration.

## 📱 App Structure


### Source Code (`app/src/main/java/com/example/racingcargame/`)

| File | Purpose | Key Responsibilities |
|------|---------|---------------------|
| **`ConfigActivity.kt`** | Configuration launcher | Select inference backend, camera (Front/Back), flip mode (H/V) |
| **`MainActivity.kt`** | Main game activity | Camera setup, hand tracking pipeline, gesture processing, statistics tracking, CSV export |
| **`GameView.kt`** | Custom game view | Car physics, road rendering, collision detection, score calculation, pause/resume logic |
| **`GestureClassifier.kt`** | Gesture recognition | Loads `gesture.tflite` model, classifies 126 landmark features into 8 gesture classes |
| **`QnnHandPipeline.kt`** | QNN inference pipeline | Manages hand detector + landmarker on Hexagon NPU, processes frames, returns landmarks |
| **`HandDetectorProcessor.kt`** | Hand detection utils | Preprocessing utilities for hand detection |
| **`HandLandmarkProcessor.kt`** | Landmark processing utils | Postprocessing utilities for landmarks |
| **`CameraUtils.kt`** | Camera helpers | Image rotation, bitmap conversion, camera lifecycle utilities |
| **`QnnHandUtils.kt`** | QNN utility functions | Helper functions for QNN delegate initialization and tensor operations |

### Layouts (`app/src/main/res/layout/`)

| File | Purpose |
|------|---------|
| **`activity_config.xml`** | Initial configuration screen with backend/camera selection dropdowns |
| **`activity_main.xml`** | Game UI with camera preview, game view, control buttons, statistics display |
| **`pause_overlay.xml`** | Statistics overlay shown during pause mode with detailed metrics |

### Models & Assets (`app/src/main/assets/`)

| File | Type | Purpose | Size |
|------|------|---------|------|
| **`gesture.tflite`** | TFLite | Gesture classifier (4 nodes) | ~100 KB |
| **`hand_landmarker.task`** | MediaPipe | Bundled hand tracking for Mediapipe CPU/GPU/NPU modes | 7.5 MB |
| **`mediapipe_hand-handdetector.tflite`** | TFLite | Hand detector for QNN mode (272 nodes) | 6.8 MB |
| **`mediapipe_hand-handlandmarkdetector.tflite`** | TFLite | Hand landmarker for QNN mode (165 nodes) | 7.7 MB |
| **`labels.txt`** | Text | 8 gesture class labels | < 1 KB |
| **`anchors.bin`** | Binary | Palm detection anchors | 46 KB |

### Native Libraries (`app/src/main/jniLibs/arm64-v8a/`)

19 Qualcomm QNN `.so` files for Hexagon NPU support (~185 MB total, tracked via Git LFS)
- HTP backend for multiple Hexagon versions (v68, v69, v73, v75, v79)



## 🎮 How It Works

1. **Camera Input** → Captures real-time video from device camera
2. **Hand Detection** → MediaPipe detects hands in the frame
3. **Landmark Extraction** → Extracts 21 hand keypoints (x, y, z coordinates)
4. **Gesture Classification** → TensorFlow Lite model classifies gesture (left/right/stop)
5. **Game Control** → Car moves based on detected gesture


## 🚀 Build & Run

### Prerequisites
- **Android Studio** (latest version)
- **Android Device** with API 24+ (Android 7.0+)
- **Camera permission** enabled

### Steps

1. **Clone the repository** (Git LFS required)
   ```bash
   # Install Git LFS first (if not installed)
   # Ubuntu/Debian: sudo apt install git-lfs
   # macOS: brew install git-lfs
   # Windows: Download from https://git-lfs.github.com/
   
   git lfs install
   git clone https://github.com/RISHABH914/15_dominator069.git
   cd 15_dominator069/Code/RacingCarGame
   ```
   
   > **Note:** This repo uses Git LFS for large files (models, native libraries).
   > Without Git LFS, you'll get placeholder files instead of actual binaries.

2. **Open in Android Studio**
   - File → Open → Select `RacingCarGame` folder
   - Wait for Gradle sync to complete

3. **Connect Android Device**
   - Enable Developer Options & USB Debugging
   - Connect via USB and authorize

4. **Build and Run**
   - Click Run (▶️) button or press `Shift + F10`
   - Select your device from the list

## 🎯 Usage

1. **Launch App** → Grant camera permission when prompted
3. **Position Hand** → Keep hand visible in camera frame
4. **Control Car** → Control the car using gestures.

## 📦 Key Dependencies

```kotlin
// AI/ML
implementation("com.google.mediapipe:tasks-vision:0.10.14")
implementation("org.tensorflow:tensorflow-lite:2.13.0")

// Qualcomm QNN
implementation(files("libs/QNN-2.26.0.jniLibs.aar"))
```

## 🐛 Troubleshooting

**Camera not working?**
- Check camera permission in Settings → Apps → RacingCarGame

**App crashes on launch?**
- Ensure device supports API 24+ (Android 7.0+)

**Poor performance?**
- Close background apps

