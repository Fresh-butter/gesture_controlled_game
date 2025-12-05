package com.example.racingcargame

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.example.racingcargame.databinding.ActivityMainBinding
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import com.google.mediapipe.tasks.core.Delegate
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.*
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import com.qualcomm.qti.QnnDelegate
import java.io.FileInputStream
import java.io.File
import java.io.FileWriter
import java.nio.channels.FileChannel
import android.os.Environment
import java.text.SimpleDateFormat
import java.util.*
import kotlin.math.sqrt


class MainActivity : ComponentActivity() {

    private lateinit var binding: ActivityMainBinding
    private var handLandmarker: HandLandmarker? = null
    private lateinit var cameraExecutor: ExecutorService

    // These are all correct
    private var handDetectorInterpreter: Interpreter? = null
    private var handLandmarkInterpreter: Interpreter? = null
    private var qnnHandPipeline: QnnHandPipeline? = null
    private var classifier: GestureClassifier? = null

    // Benchmarking variables - Live stats
    private var frameCount: Long = 0
    private var lastFpsUpdateTime: Long = System.currentTimeMillis()
    private var currentFps: Float = 0f
    private var lastInferenceTime: Long = 0 // in nanoseconds (ns)
    private var handsDetected: Int = 0
    private var currentGesture: String = "None"
    private var currentConfidence: Float = 0f
    
    // Benchmarking variables - Detailed statistics
    private var isPaused: Boolean = false
    private var sessionStartTime: Long = System.nanoTime() // Use nanoTime for precision
    private val fpsHistory = mutableListOf<Float>()
    private val inferenceTimeHistory = mutableListOf<Long>() // in nanoseconds (ns)
    private val handsDetectedHistory = mutableListOf<Int>()
    private val gestureHistory = mutableMapOf<String, Int>()
    private var totalFramesProcessed: Long = 0
    private var framesWithHandsDetected: Long = 0

    // ... (Companion Object is correct) ...
    companion object {
        const val EXTRA_DELEGATE = "EXTRA_DELEGATE"
        const val EXTRA_CAMERA = "EXTRA_CAMERA"
        const val EXTRA_FLIP_ORIENTATION = "EXTRA_FLIP_ORIENTATION"
        // MediaPipe Tasks API delegates
        const val DELEGATE_MEDIAPIPE_CPU = 0
        const val DELEGATE_MEDIAPIPE_GPU = 1
        const val DELEGATE_MEDIAPIPE_NPU = 2
        // QNN delegate (only HTP/NPU)
        const val DELEGATE_QNN_HTP = 3  // QNN HTP (Hexagon Tensor Processor / NPU)
        const val CAMERA_FRONT = 0
        const val CAMERA_BACK = 1
        const val FLIP_HORIZONTAL = 0  // For normal devices
        const val FLIP_VERTICAL = 1    // For QIDK devices
        private const val TAG = "HandGestureGame"
    }

    private var selectedDelegate: Int = DELEGATE_MEDIAPIPE_GPU // Default to GPU MediaPipe Tasks
    private val TAG = "HandGestureGame"
    private var selectedCamera: Int = CAMERA_FRONT
    private var flipOrientation: Int = FLIP_HORIZONTAL
    private var lastLabel: String = "NONE"

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Log.e(TAG, "Camera permission denied")
        }

    // ... (onCreate is correct) ...
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        // Hide status bar and make fullscreen immersive
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val windowInsetsController = WindowCompat.getInsetsController(window, window.decorView)
        windowInsetsController.apply {
            hide(WindowInsetsCompat.Type.statusBars())
            hide(WindowInsetsCompat.Type.navigationBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
        
        // Keep screen on during gameplay
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        cameraExecutor = Executors.newSingleThreadExecutor()
        
        // Get intent extras
        selectedDelegate = intent.getIntExtra(EXTRA_DELEGATE, DELEGATE_MEDIAPIPE_GPU)
        selectedCamera = intent.getIntExtra(EXTRA_CAMERA, CAMERA_FRONT)
        flipOrientation = intent.getIntExtra(EXTRA_FLIP_ORIENTATION, FLIP_HORIZONTAL)
        
        try {
            classifier = GestureClassifier(applicationContext, "gesture.tflite", "labels.txt")
            Log.d(TAG, "GestureClassifier loaded")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load classifier", e)
        }
        setupTouchControls()
        setupPauseOverlay()
        startStatsUpdater()
        setupHandLandmarker()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }


    /** MediaPipe HandLandmarker setup */
    private fun setupHandLandmarker() {
        // --- MODIFICATION 1: ADD qnnHandPipeline = null ---
        handLandmarker?.close()
        handLandmarker = null
        handDetectorInterpreter?.close()
        handDetectorInterpreter = null
        handLandmarkInterpreter?.close()
        handLandmarkInterpreter = null
        qnnHandPipeline = null // <-- YOU MISSED THIS
        // --- END MODIFICATION ---

        try {
            when (selectedDelegate) {
                DELEGATE_MEDIAPIPE_CPU, DELEGATE_MEDIAPIPE_GPU, DELEGATE_MEDIAPIPE_NPU -> {
                    // ... (Your original .task code is correct) ...
                    Log.d(TAG, "Using MediaPipe .task library for CPU/GPU/NNAPI")
                    val baseOptionsBuilder = BaseOptions.builder()
                        .setModelAssetPath("hand_landmarker.task")

                    if (selectedDelegate == DELEGATE_MEDIAPIPE_CPU) {
                        baseOptionsBuilder.setDelegate(Delegate.CPU)
                        Log.d(TAG, "MediaPipe delegate set to CPU")
                    } else if (selectedDelegate == DELEGATE_MEDIAPIPE_GPU) {
                        baseOptionsBuilder.setDelegate(Delegate.GPU)
                        Log.d(TAG, "MediaPipe delegate set to GPU")
                    } else {
                        Log.d(TAG, "MediaPipe delegate set to Automatic (Default/NNAPI)")
                    }

                    val baseOptions = baseOptionsBuilder.build()
                    val options = HandLandmarker.HandLandmarkerOptions.builder()
                        .setBaseOptions(baseOptions)
                        .setRunningMode(RunningMode.LIVE_STREAM)
                        .setNumHands(2)
                        .setResultListener { result: HandLandmarkerResult, _ ->
                            processLandmarks(result)
                        }
                        .build()
                    handLandmarker = HandLandmarker.createFromOptions(this, options)
                    Log.d(TAG, "HandLandmarker (.task) initialized")
                }

                DELEGATE_QNN_HTP -> {
                    // QNN HTP Backend initialization
                    Log.i(TAG, "Initializing QNN HTP (Hexagon NPU) pipeline")

                    // Create the interpreters with HTP backend
                    handDetectorInterpreter = createQnnInterpreter("mediapipe_hand-handdetector.tflite")
                    handLandmarkInterpreter = createQnnInterpreter("mediapipe_hand-handlandmarkdetector.tflite")

                    // Create the pipeline manager
                    qnnHandPipeline = QnnHandPipeline(
                        applicationContext,
                        handDetectorInterpreter!!,
                        handLandmarkInterpreter!!
                    )

                    Log.i(TAG, "QNN HTP Pipeline initialized successfully")
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "HandLandmarker init failed", e)
        }
    }

    private fun createQnnInterpreter(modelPath: String): Interpreter {
        val qnnOptions = QnnDelegate.Options()
        
        // Set HTP backend (Hexagon NPU)
        qnnOptions.setBackendType(QnnDelegate.Options.BackendType.HTP_BACKEND)
        qnnOptions.setSkelLibraryDir(applicationInfo.nativeLibraryDir)
        qnnOptions.setLogLevel(QnnDelegate.Options.LogLevel.LOG_LEVEL_WARN)
        
        Log.i(TAG, "QNN Backend: HTP (Hexagon/NPU)")
        Log.i(TAG, "QNN native library directory: ${applicationInfo.nativeLibraryDir}")

        val qnnDelegate: QnnDelegate
        try {
            Log.i(TAG, "Creating QNN HTP Delegate...")
            qnnDelegate = QnnDelegate(qnnOptions)
            Log.i(TAG, "✓ QNN HTP Delegate created successfully")
        } catch (e: UnsupportedOperationException) {
            Log.e(TAG, "✗ Failed to create QNN Delegate (Unsupported): ${e.message}", e)
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "✗ Unexpected error creating QNN Delegate: ${e.message}", e)
            throw e
        }

        val interpreterOptions = Interpreter.Options()
        interpreterOptions.addDelegate(qnnDelegate)
        interpreterOptions.numThreads = 4

        Log.i(TAG, "Initializing QNN Interpreter for: $modelPath")
        try {
            val assetFileDescriptor = assets.openFd(modelPath)
            val fileInputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
            val fileChannel = fileInputStream.channel
            val startOffset = assetFileDescriptor.startOffset
            val declaredLength = assetFileDescriptor.declaredLength
            val modelBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
            
            Log.i(TAG, "Model file loaded: size=${declaredLength} bytes")
            val interpreter = Interpreter(modelBuffer, interpreterOptions)
            Log.i(TAG, "✓ Successfully initialized QNN Interpreter for: $modelPath")
            
            fileInputStream.close()
            assetFileDescriptor.close()
            return interpreter
        } catch (e: Exception) {
            Log.e(TAG, "✗ Failed to create Interpreter: ${e.message}", e)
            throw e
        }
    }

    // ... (processLandmarks is correct) ...
    private fun processLandmarks(result: HandLandmarkerResult) {
        if (isPaused) return // Skip processing when paused
        
        val startTime = System.nanoTime() // Use nanoTime for precision
        
        val landmarksList = result.landmarks()
        handsDetected = landmarksList.size
        totalFramesProcessed++
        
        // Track statistics
        handsDetectedHistory.add(handsDetected)
        if (handsDetected > 0) {
            framesWithHandsDetected++
        }
        
        if (landmarksList.isEmpty()) {
            currentGesture = "None"
            currentConfidence = 0f
            runOnUiThread { mapLabelToGame("Stop") }
            lastInferenceTime = System.nanoTime() - startTime // Keep in nanoseconds
            inferenceTimeHistory.add(lastInferenceTime)
            updateFps()
            return
        }
        val features = FloatArray(126) { 0f }
        val handednessList = result.handednesses()
        for ((handIdx, landmarks) in landmarksList.withIndex()) {
            val handCategory = handednessList[handIdx][0]
            val offset = if (handCategory.categoryName() == "Left") 63 else 0
            for ((i, lm) in landmarks.withIndex()) {
                features[offset + i * 3] = lm.x()
                features[offset + i * 3 + 1] = lm.y()
                features[offset + i * 3 + 2] = lm.z()
            }
        }
        cameraExecutor.execute {
            try {
                val (label, confidence) = classifier?.classify(features) ?: Pair("Unknown", 0f)
                currentGesture = label
                currentConfidence = confidence
                
                // Track gesture history
                gestureHistory[label] = (gestureHistory[label] ?: 0) + 1
                
                runOnUiThread {
                    if (label != lastLabel) {
                        clearAllGameControls()
                        mapLabelToGame(label)
                        lastLabel = label
                    } else {
                        mapLabelToGame(label) // continuous actions
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Classification failed", e)
            } finally {
                lastInferenceTime = System.nanoTime() - startTime // Keep in nanoseconds
                inferenceTimeHistory.add(lastInferenceTime)
                updateFps()
            }
        }
    }

    // ... (processQnnResult is correct) ...
    private fun processQnnResult(results: List<HandLandmarkResult>, inferenceTime: Long) {
        if (isPaused) return // Skip processing when paused
        
        handsDetected = results.size
        totalFramesProcessed++
        
        // Track statistics
        handsDetectedHistory.add(handsDetected)
        if (handsDetected > 0) {
            framesWithHandsDetected++
        }
        
        // Store inference time
        lastInferenceTime = inferenceTime
        inferenceTimeHistory.add(inferenceTime)
        updateFps()
        
        if (results.isEmpty()) {
            currentGesture = "None"
            currentConfidence = 0f
            runOnUiThread { mapLabelToGame("Stop") }
            return
        }
        val features = FloatArray(126) { 0f }
        var leftHandProcessed = false
        var rightHandProcessed = false
        for (hand in results) {
            val isRightHand = hand.handedness
            val landmarks = hand.landmarks
            if (isRightHand && !rightHandProcessed) {
                landmarks.copyInto(features, destinationOffset = 0)
                rightHandProcessed = true
            } else if (!isRightHand && !leftHandProcessed) {
                landmarks.copyInto(features, destinationOffset = 63)
                leftHandProcessed = true
            }
            if (leftHandProcessed && rightHandProcessed) break
        }
        cameraExecutor.execute {
            try {
                val (label, confidence) = classifier?.classify(features) ?: Pair("Unknown", 0f)
                currentGesture = label
                currentConfidence = confidence
                
                // Track gesture history
                gestureHistory[label] = (gestureHistory[label] ?: 0) + 1
                
                runOnUiThread {
                    if (label != lastLabel) {
                        clearAllGameControls()
                        mapLabelToGame(label)
                        lastLabel = label
                    } else {
                        mapLabelToGame(label)
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Classification failed (QNN)", e)
            }
            // Note: FPS and inference time are already tracked at the beginning of this function
        }
    }


    // ... (mapLabelToGame, clearAllGameControls, setupTouchControls, startSpeedUpdater, startCamera are all correct) ...
    private fun mapLabelToGame(label: String) {
        val gameView = binding.gameView
        when (label) {
            "Right" -> gameView.startTurningRight(true)
            "Left" -> gameView.startTurningLeft(true)
            "Accelerate" -> gameView.startAccelerating(true)
            "Stop" -> clearAllGameControls()
            "Acc+Left" -> {
                gameView.startAccelerating(true)
                gameView.startTurningLeft(true)
            }
            "Acc+Right" -> {
                gameView.startAccelerating(true)
                gameView.startTurningRight(true)
            }
            "Stop+Left" -> {
                gameView.startBraking(true)
                gameView.startTurningLeft(true)
            }
            "Stop+Right" -> {
                gameView.startBraking(true)
                gameView.startTurningRight(true)
            }
            else -> clearAllGameControls()
        }
    }

    private fun clearAllGameControls() {
        val gameView = binding.gameView
        gameView.startAccelerating(false)
        gameView.startBraking(false)
        gameView.startTurningLeft(false)
        gameView.startTurningRight(false)
    }

    private fun setupTouchControls() {
        val gameView = binding.gameView
        binding.btnAccelerate.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> gameView.startAccelerating(true)
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> gameView.startAccelerating(false)
            }
            true
        }
        binding.btnDecelerate.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> gameView.startBraking(true)
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> gameView.startBraking(false)
            }
            true
        }
        binding.btnLeft.setOnClickListener { gameView.moveLeft() }
        binding.btnRight.setOnClickListener { gameView.moveRight() }
    }
    
    private fun setupPauseOverlay() {
        binding.btnPauseResume.setOnClickListener {
            togglePause()
        }
        
        val pauseOverlay = binding.root.findViewById<View>(R.id.pauseOverlay)
        pauseOverlay.findViewById<View>(R.id.btnResume).setOnClickListener {
            togglePause()
        }
        
        pauseOverlay.findViewById<View>(R.id.btnExportCSV).setOnClickListener {
            exportToCSV()
        }
        
        pauseOverlay.findViewById<View>(R.id.btnReset).setOnClickListener {
            resetStatistics()
            updatePauseStatistics() // Refresh the display immediately
            Toast.makeText(this, "Statistics Reset", Toast.LENGTH_SHORT).show()
        }
    }
    
    private fun togglePause() {
        isPaused = !isPaused
        val pauseOverlay = binding.root.findViewById<View>(R.id.pauseOverlay)
        
        if (isPaused) {
            // Show pause overlay
            pauseOverlay.visibility = View.VISIBLE
            binding.gameView.pauseGame()
            binding.btnPauseResume.text = "▶"  // Change to play icon
            
            // Hide game control buttons
            binding.btnLeft.visibility = View.GONE
            binding.btnRight.visibility = View.GONE
            binding.btnAccelerate.visibility = View.GONE
            binding.btnDecelerate.visibility = View.GONE
            
            updatePauseStatistics()
        } else {
            // Hide pause overlay
            pauseOverlay.visibility = View.GONE
            binding.gameView.resumeGame()
            binding.btnPauseResume.text = "⏸"  // Change back to pause icon
            
            // Show game control buttons
            binding.btnLeft.visibility = View.VISIBLE
            binding.btnRight.visibility = View.VISIBLE
            binding.btnAccelerate.visibility = View.VISIBLE
            binding.btnDecelerate.visibility = View.VISIBLE
        }
    }
    
    private fun updatePauseStatistics() {
        val pauseOverlay = binding.root.findViewById<View>(R.id.pauseOverlay)
        val sessionInfo = pauseOverlay.findViewById<TextView>(R.id.sessionInfo)
        val fpsStats = pauseOverlay.findViewById<TextView>(R.id.fpsStats)
        val inferenceStats = pauseOverlay.findViewById<TextView>(R.id.inferenceStats)
        val detectionStats = pauseOverlay.findViewById<TextView>(R.id.detectionStats)
        
        // Calculate runtime with nanosecond precision
        val runtimeNanos = System.nanoTime() - sessionStartTime
        val runtimeSeconds = runtimeNanos / 1_000_000_000.0
        val runtimeMinutes = (runtimeSeconds / 60).toInt()
        val runtimeSecondsRemainder = runtimeSeconds % 60
        
        // Get delegate name
        val delegateName = when (selectedDelegate) {
            DELEGATE_MEDIAPIPE_CPU -> "MediaPipe CPU"
            DELEGATE_MEDIAPIPE_GPU -> "MediaPipe GPU"
            DELEGATE_MEDIAPIPE_NPU -> "MediaPipe NPU"
            DELEGATE_QNN_HTP -> "QNN HTP"
            else -> "Unknown"
        }
        
        val cameraName = if (selectedCamera == CAMERA_FRONT) "Front" else "Back"
        val flipModeName = if (flipOrientation == FLIP_HORIZONTAL) "Horizontal" else "Vertical"
        
        // Session Info
        sessionInfo.text = buildString {
            appendLine("Total Runtime: ${runtimeMinutes}m ${String.format("%.3f", runtimeSecondsRemainder)}s")
            appendLine("Total Frames: $totalFramesProcessed")
            appendLine("Selected Backend: $delegateName")
            appendLine("Camera: $cameraName")
            append("Flip Mode: $flipModeName")
        }
        
        // FPS Statistics
        if (fpsHistory.isNotEmpty()) {
            val sortedFps = fpsHistory.sorted()
            fpsStats.text = buildString {
                appendLine("Mean FPS: ${String.format("%.3f", fpsHistory.average())}")
                appendLine("Median FPS: ${String.format("%.3f", median(sortedFps))}")
                appendLine("Min FPS: ${String.format("%.3f", sortedFps.first())}")
                appendLine("Max FPS: ${String.format("%.3f", sortedFps.last())}")
                appendLine("P95 FPS: ${String.format("%.3f", percentile(sortedFps, 95))}")
                appendLine("P99 FPS: ${String.format("%.3f", percentile(sortedFps, 99))}")
                append("Std Dev: ${String.format("%.3f", standardDeviation(fpsHistory))}")
            }
        } else {
            fpsStats.text = "No data collected yet"
        }
        
        // Inference Time Statistics (in nanoseconds)
        if (inferenceTimeHistory.isNotEmpty()) {
            val sortedInference = inferenceTimeHistory.sorted()
            inferenceStats.text = buildString {
                appendLine("Mean: ${String.format("%,.0f", inferenceTimeHistory.average())} ns")
                appendLine("Median: ${String.format("%,d", median(sortedInference))} ns")
                appendLine("Min: ${String.format("%,d", sortedInference.first())} ns")
                appendLine("Max: ${String.format("%,d", sortedInference.last())} ns")
                appendLine("P95: ${String.format("%,d", percentile(sortedInference, 95))} ns")
                appendLine("P99: ${String.format("%,d", percentile(sortedInference, 99))} ns")
                append("Std Dev: ${String.format("%,.0f", standardDeviation(inferenceTimeHistory.map { it.toFloat() }))} ns")
            }
        } else {
            inferenceStats.text = "No data collected yet"
        }
        
        // Detection Statistics
        if (handsDetectedHistory.isNotEmpty()) {
            val avgHands = handsDetectedHistory.average()
            val detectionRate = (framesWithHandsDetected.toFloat() / totalFramesProcessed * 100)
            val mostCommonGesture = gestureHistory.maxByOrNull { it.value }?.key ?: "None"
            
            detectionStats.text = buildString {
                appendLine("Avg Hands Detected: ${String.format("%.3f", avgHands)}")
                appendLine("Detection Success Rate: ${String.format("%.2f", detectionRate)}%")
                append("Most Common Gesture: $mostCommonGesture")
            }
        } else {
            detectionStats.text = "No data collected yet"
        }
    }
    
    private fun resetStatistics() {
        sessionStartTime = System.nanoTime() // Use nanoTime for precision
        fpsHistory.clear()
        inferenceTimeHistory.clear()
        handsDetectedHistory.clear()
        gestureHistory.clear()
        totalFramesProcessed = 0
        framesWithHandsDetected = 0
        frameCount = 0
        lastFpsUpdateTime = System.currentTimeMillis()
    }
    
    private fun exportToCSV() {
        try {
            val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.getDefault()).format(Date())
            val fileName = "benchmark_${timestamp}.csv"
            
            val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val file = File(downloadsDir, fileName)
            
            FileWriter(file).use { writer ->
                // Write header
                writer.append("Metric,Value\n")
                
                // Session Info
                val runtimeNanos = System.nanoTime() - sessionStartTime
                val runtimeSeconds = runtimeNanos / 1_000_000_000.0
                writer.append("Total Runtime (seconds),${String.format("%.6f", runtimeSeconds)}\n")
                writer.append("Total Frames,$totalFramesProcessed\n")
                writer.append("Selected Backend,${when (selectedDelegate) {
                    DELEGATE_MEDIAPIPE_CPU -> "MediaPipe CPU"
                    DELEGATE_MEDIAPIPE_GPU -> "MediaPipe GPU"
                    DELEGATE_MEDIAPIPE_NPU -> "MediaPipe NPU"
                    DELEGATE_QNN_HTP -> "QNN HTP"
                    else -> "Unknown"
                }}\n")
                writer.append("Camera,${if (selectedCamera == CAMERA_FRONT) "Front" else "Back"}\n")
                writer.append("Flip Mode,${if (flipOrientation == FLIP_HORIZONTAL) "Horizontal" else "Vertical"}\n\n")
                
                // FPS Statistics
                if (fpsHistory.isNotEmpty()) {
                    val sortedFps = fpsHistory.sorted()
                    writer.append("FPS Mean,${String.format("%.4f", fpsHistory.average())}\n")
                    writer.append("FPS Median,${String.format("%.4f", median(sortedFps))}\n")
                    writer.append("FPS Min,${String.format("%.4f", sortedFps.first())}\n")
                    writer.append("FPS Max,${String.format("%.4f", sortedFps.last())}\n")
                    writer.append("FPS P95,${String.format("%.4f", percentile(sortedFps, 95))}\n")
                    writer.append("FPS P99,${String.format("%.4f", percentile(sortedFps, 99))}\n")
                    writer.append("FPS Std Dev,${String.format("%.4f", standardDeviation(fpsHistory))}\n\n")
                }
                
                // Inference Time Statistics (in nanoseconds)
                if (inferenceTimeHistory.isNotEmpty()) {
                    val sortedInference = inferenceTimeHistory.sorted()
                    writer.append("Inference Mean (ns),${String.format("%.0f", inferenceTimeHistory.average())}\n")
                    writer.append("Inference Median (ns),${median(sortedInference)}\n")
                    writer.append("Inference Min (ns),${sortedInference.first()}\n")
                    writer.append("Inference Max (ns),${sortedInference.last()}\n")
                    writer.append("Inference P95 (ns),${percentile(sortedInference, 95)}\n")
                    writer.append("Inference P99 (ns),${percentile(sortedInference, 99)}\n")
                    writer.append("Inference Std Dev (ns),${String.format("%.0f", standardDeviation(inferenceTimeHistory.map { it.toFloat() }))}\n\n")
                }
                
                // Detection Statistics
                if (handsDetectedHistory.isNotEmpty()) {
                    writer.append("Avg Hands Detected,${String.format("%.4f", handsDetectedHistory.average())}\n")
                    writer.append("Detection Success Rate (%),${String.format("%.3f", framesWithHandsDetected.toFloat() / totalFramesProcessed * 100)}\n")
                    writer.append("Most Common Gesture,${gestureHistory.maxByOrNull { it.value }?.key ?: "None"}\n\n")
                }
                
                // Gesture Distribution
                writer.append("\nGesture,Count\n")
                gestureHistory.entries.sortedByDescending { it.value }.forEach { (gesture, count) ->
                    writer.append("$gesture,$count\n")
                }
            }
            
            runOnUiThread {
                Toast.makeText(this, "Exported to Downloads/$fileName", Toast.LENGTH_LONG).show()
            }
            Log.d(TAG, "Benchmark data exported to: ${file.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to export CSV", e)
            runOnUiThread {
                Toast.makeText(this, "Export failed: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }
    
    // Statistical helper functions
    private fun <T : Comparable<T>> median(sortedList: List<T>): T {
        return sortedList[sortedList.size / 2]
    }
    
    private fun <T : Comparable<T>> percentile(sortedList: List<T>, percentile: Int): T {
        val index = (sortedList.size * percentile / 100.0).toInt().coerceIn(0, sortedList.size - 1)
        return sortedList[index]
    }
    
    private fun standardDeviation(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val mean = values.average().toFloat()
        val variance = values.map { (it - mean) * (it - mean) }.average().toFloat()
        return sqrt(variance)
    }

    private fun startStatsUpdater() {
        val gameView = binding.gameView
        lifecycleScope.launch(Dispatchers.Default) {
            try {
                while (isActive) {
                    val maxSpeed = gameView.maxSpeed
                    val displaySpeed = (gameView.speed / maxSpeed) * 300
                    
                                        
                    // Build comprehensive stats string (compact horizontal layout)
                    val statsText = buildString {
                        // Display nanoseconds directly
                        appendLine("FPS: ${String.format("%.1f", currentFps)} | Inference: ${String.format("%,d", lastInferenceTime)} ns")
                        appendLine("Hands: $handsDetected | Speed: ${displaySpeed.toInt()} km/h")
                        append("$currentGesture (${String.format("%.2f", currentConfidence)})")
                    }
                    
                    withContext(Dispatchers.Main) {
                        binding.statsText.text = statsText
                    }
                    delay(50)
                }
            } catch (e: CancellationException) {
                Log.d(TAG, "StatsUpdater coroutine cancelled.")
            }
        }
    }
    
    private fun updateFps() {
        frameCount++
        val currentTime = System.currentTimeMillis()
        val elapsed = currentTime - lastFpsUpdateTime
        
        if (elapsed >= 1000) { // Update FPS every second
            currentFps = (frameCount * 1000f) / elapsed
            fpsHistory.add(currentFps) // Track for statistics
            frameCount = 0
            lastFpsUpdateTime = currentTime
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val lensFacing = if (selectedCamera == CAMERA_BACK) {
                CameraSelector.LENS_FACING_BACK
            } else {
                CameraSelector.LENS_FACING_FRONT
            }
            bindCamera(cameraProvider, lensFacing)
        }, ContextCompat.getMainExecutor(this))
    }

    /** Binds camera with desired lens facing */
    private fun bindCamera(cameraProvider: ProcessCameraProvider, lensFacing: Int) {
        val preview = Preview.Builder().build().also {
            it.setSurfaceProvider(binding.previewView.surfaceProvider)
        }
        val cameraSelector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

        val imageAnalysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        // --- MODIFICATION 3: THIS IS THE CORRECT ANALYZER BLOCK ---
        // You were missing the entire "else if (qnnHandPipeline != null)" block
        imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
            val bitmap = imageProxy.toBitmap()
            val timestamp = System.currentTimeMillis()

            // Conditionally flip the image based on orientation mode
            val bitmapToProcess: Bitmap = when (flipOrientation) {
                FLIP_HORIZONTAL -> {
                    // Flip horizontally for normal devices
                    android.graphics.Bitmap.createBitmap(
                        bitmap, 0, 0, bitmap.width, bitmap.height,
                        android.graphics.Matrix().apply { preScale(-1f, 1f) }, true
                    )
                }
                FLIP_VERTICAL -> {
                    // Flip vertically for QIDK devices
                    android.graphics.Bitmap.createBitmap(
                        bitmap, 0, 0, bitmap.width, bitmap.height,
                        android.graphics.Matrix().apply { preScale(1f, -1f) }, true
                    )
                }
                else -> bitmap
            }

            try {
                // PATH 1: Existing MediaPipe .task library
                if (handLandmarker != null) {
                    val mpImage: MPImage = BitmapImageBuilder(bitmapToProcess).build()
                    handLandmarker?.detectAsync(mpImage, timestamp)
                }
                // PATH 2: NEW QNN Interpreter pipeline
                else if (qnnHandPipeline != null) {
                    val startTime = System.nanoTime() // Start timing

                    // Run our full custom pipeline
                    val qnnResults = qnnHandPipeline!!.process(bitmapToProcess)

                    val inferenceTime = System.nanoTime() - startTime // Calculate inference time
                    
                    // Process the results with timing info
                    processQnnResult(qnnResults, inferenceTime)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Image processing error", e)
            } finally {
                // This MUST be in a finally block
                imageProxy.close()
                // We must manually recycle the flipped bitmap if we created one
                if (flipOrientation != -1 && bitmapToProcess != bitmap && !bitmapToProcess.isRecycled) {
                    bitmapToProcess.recycle()
                }
            }
        }
        // --- END MODIFICATION ---

        try {
            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis)
        } catch (e: Exception) {
            Log.e(TAG, "Camera bind failed", e)
        }
    }


    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        classifier?.close()

        // --- MODIFICATION 4: CLOSE ALL INTERPRETERS ---
        // You were missing the last two lines
        handLandmarker?.close()
        handDetectorInterpreter?.close()
        handLandmarkInterpreter?.close()
        // --- END MODIFICATION ---
    }
}