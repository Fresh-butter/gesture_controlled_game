package com.example.racingcargame

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

// Data class to hold the final output of Stage 2
data class HandLandmarkResult(
    val landmarks: FloatArray, // 21 landmarks (x, y, z)
    val handedness: Boolean, // true = Right, false = Left
    val score: Float
)

class HandLandmarkProcessor(
    private val interpreter: Interpreter
) {
    companion object {
        private const val TAG = "HandLandmarkProcessor"
        private const val INPUT_SIZE = 256 // mediapipe_hand-handlandmarkdetector.tflite
        private const val NUM_LANDMARKS = 21
        private const val MIN_LANDMARK_SCORE = 0.5f // From app.py constructor
    }

    // Pre-allocated buffers
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * INPUT_SIZE * INPUT_SIZE * 3 * 4)
            .order(ByteOrder.nativeOrder())

    // Output 0: ld_scores [1, 1] (Landmark score)
    private val outputScores: ByteBuffer =
        ByteBuffer.allocateDirect(1 * 1 * 4).order(ByteOrder.nativeOrder())

    // Output 1: lr [1, 1] (Handedness, 0.0 for Left, 1.0 for Right)
    private val outputHandedness: ByteBuffer =
        ByteBuffer.allocateDirect(1 * 1 * 4).order(ByteOrder.nativeOrder())

    // Output 2: landmarks [1, 63] (21 landmarks * 3 (x, y, z))
    private val outputLandmarks: ByteBuffer =
        ByteBuffer.allocateDirect(1 * NUM_LANDMARKS * 3 * 4).order(ByteOrder.nativeOrder())

    private val outputs: MutableMap<Int, Any> = mutableMapOf(
        0 to outputScores,
        1 to outputHandedness,
        2 to outputLandmarks
    )

    // Reusable objects for warping
    private val warpCanvas: Canvas
    private val warpPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val warpedBitmap: Bitmap =
        Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)

    init {
        inputBuffer.order(ByteOrder.nativeOrder())
        outputScores.order(ByteOrder.nativeOrder())
        outputHandedness.order(ByteOrder.nativeOrder())
        outputLandmarks.order(ByteOrder.nativeOrder())
        warpCanvas = Canvas(warpedBitmap)
    }

    /**
     * Main processing function for this stage.
     * Takes the original bitmap and a hand region, returns detected landmarks.
     */
    fun process(
        originalBitmap: Bitmap,
        handRegion: HandRegion
    ): HandLandmarkResult? {

        // 1. Calculate affine transform
        // [cite: 105, 181]
        val matrix = QnnHandUtils.computeBoxAffineCropResizeMatrix(
            handRegion.corners,
            INPUT_SIZE,
            INPUT_SIZE
        )

        // 2. Warp the original bitmap into the 256x256 input bitmap
        // This replicates `cv2.warpAffine` [cite: 106, 282]
        warpCanvas.drawBitmap(originalBitmap, matrix, warpPaint)

        // 3. Convert warped bitmap to ByteBuffer
        bitmapToFloatBuffer(warpedBitmap)

        // 4. Run landmark inference
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

        // 5. Post-process
        outputScores.rewind()
        outputHandedness.rewind()
        outputLandmarks.rewind()

        val score = outputScores.asFloatBuffer().get(0)

        // [cite: 111]
        if (score < MIN_LANDMARK_SCORE) {
            return null
        }

        // [cite: 115]
        val handedness = outputHandedness.asFloatBuffer().get(0) > 0.5f // 1.0 == Right

        // 6. Get landmarks and map them back to original image space
        val landmarks = FloatArray(NUM_LANDMARKS * 3)
        val landmarkPoints = FloatArray(NUM_LANDMARKS * 2) // For matrix mapping

        val landmarkBuffer = outputLandmarks.asFloatBuffer()
        for (i in 0 until NUM_LANDMARKS) {
            val x = landmarkBuffer.get(i * 3 + 0)
            val y = landmarkBuffer.get(i * 3 + 1)
            val z = landmarkBuffer.get(i * 3 + 2) // Z is not transformed

            // Convert [0,1] to pixel space [0, 256]
            // [cite: 109]
            val pixelX = x * INPUT_SIZE
            val pixelY = y * INPUT_SIZE

            landmarkPoints[i * 2 + 0] = pixelX
            landmarkPoints[i * 2 + 1] = pixelY

            // Store Z (normalized)
            landmarks[i * 3 + 2] = z
        }

        // 7. Apply inverse affine transform to map points back
        // [cite: 113]
        val inverseMatrix = QnnHandUtils.invertAffineMatrix(matrix)
        // [cite: 114]
        val originalSpacePoints = QnnHandUtils.applyAffineToPoints(landmarkPoints, inverseMatrix)

        // 8. Populate the final landmark array
        for (i in 0 until NUM_LANDMARKS) {
            landmarks[i * 3 + 0] = originalSpacePoints[i * 2 + 0] // Original X
            landmarks[i * 3 + 1] = originalSpacePoints[i * 2 + 1] // Original Y
            // Z was already set
        }

        return HandLandmarkResult(landmarks, handedness, score)
    }

    /**
     * Converts a 256x256 ARGB Bitmap into the class's inputBuffer (1x256x256x3 Float).
     */
    private fun bitmapToFloatBuffer(bitmap: Bitmap) {
        inputBuffer.rewind()

        val intValues = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(intValues, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        for (i in 0 until (INPUT_SIZE * INPUT_SIZE)) {
            val pixel = intValues[i]
            // Models expect [0, 1]
            inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255.0f) // Red
            inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255.0f)  // Green
            inputBuffer.putFloat((pixel and 0xFF) / 255.0f)          // Blue
        }
    }
}