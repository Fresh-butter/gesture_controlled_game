package com.example.racingcargame

import android.content.Intent
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.example.racingcargame.databinding.ActivityConfigBinding

class ConfigActivity : AppCompatActivity() {

    private lateinit var binding: ActivityConfigBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        // Enable edge-to-edge display (handles camera cutouts properly)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        
        // Setup view binding
        binding = ActivityConfigBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Handle window insets for camera cutouts and system bars
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { view, windowInsets ->
            val insets = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            
            // Apply padding to avoid camera cutouts and system bars
            view.setPadding(
                insets.left,
                insets.top,
                insets.right,
                insets.bottom
            )
            
            WindowInsetsCompat.CONSUMED
        }

        // Set the click listener for our start button
        binding.btnStartGame.setOnClickListener {
            startGame()
        }
    }

    private fun startGame() {
        // Create an Intent to launch MainActivity
        val intent = Intent(this, MainActivity::class.java).apply {

            // 1. Get the selected delegate
            val delegate = when (binding.radioGroupDelegate.checkedRadioButtonId) {
                R.id.radioMediaPipeCpu -> DELEGATE_MEDIAPIPE_CPU
                R.id.radioMediaPipeGpu -> DELEGATE_MEDIAPIPE_GPU
                R.id.radioMediaPipeNpu -> DELEGATE_MEDIAPIPE_NPU
                R.id.radioQnnHtp -> DELEGATE_QNN_HTP
                else -> DELEGATE_MEDIAPIPE_GPU // Default to MediaPipe GPU
            }

            // 2. Get the selected camera
            val camera = when (binding.radioGroupCamera.checkedRadioButtonId) {
                R.id.radioBackCamera -> CAMERA_BACK
                else -> CAMERA_FRONT // Default to Front
            }

            // 3. Get the camera flip orientation
            val flipOrientation = when (binding.radioGroupFlipOrientation.checkedRadioButtonId) {
                R.id.radioFlipVertical -> FLIP_VERTICAL
                else -> FLIP_HORIZONTAL // Default to Horizontal for normal devices
            }

            // 4. Put all these settings into the Intent as "extras"
            // These extras will be read by MainActivity
            putExtra(EXTRA_DELEGATE, delegate)
            putExtra(EXTRA_CAMERA, camera)
            putExtra(EXTRA_FLIP_ORIENTATION, flipOrientation)
        }

        // Launch MainActivity
        startActivity(intent)

        // Finish this ConfigActivity so the user can't go "back" to it
        finish()
    }

    // We need to define the "keys" for our extras
    // We'll also define the values for camera/delegate choices
    // MainActivity will use these same definitions
    companion object {
        // Keys for Intent Extras
        const val EXTRA_DELEGATE = "EXTRA_DELEGATE"
        const val EXTRA_CAMERA = "EXTRA_CAMERA"
        const val EXTRA_FLIP_ORIENTATION = "EXTRA_FLIP_ORIENTATION"

        // Values for Delegate - MediaPipe Tasks API
        const val DELEGATE_MEDIAPIPE_CPU = 0
        const val DELEGATE_MEDIAPIPE_GPU = 1
        const val DELEGATE_MEDIAPIPE_NPU = 2
        
        // Values for Delegate - QNN (only HTP/NPU)
        const val DELEGATE_QNN_HTP = 3  // QNN HTP (Hexagon Tensor Processor / NPU)

        // Values for Camera
        const val CAMERA_FRONT = 0
        const val CAMERA_BACK = 1

        // Values for Flip Orientation
        const val FLIP_HORIZONTAL = 0  // For normal devices
        const val FLIP_VERTICAL = 1    // For QIDK devices

        private const val TAG = "HandGestureGame" // (In MainActivity)
    }
}