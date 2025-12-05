package com.example.racingcargame

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter

/**
 * Manages the entire two-stage custom QNN hand pipeline.
 *
 * This class holds the two interpreters and their respective processors,
 * coordinating the flow of data from detector to landmark model.
 */
class QnnHandPipeline(
    context: Context,
    handDetectorInterpreter: Interpreter,
    handLandmarkInterpreter: Interpreter
) {
    companion object {
        private const val TAG = "QnnHandPipeline"
    }

    // Stage 1: Hand Detection
    private val detectorProcessor = HandDetectorProcessor(context, handDetectorInterpreter)

    // Stage 2: Hand Landmark Detection
    private val landmarkProcessor = HandLandmarkProcessor(handLandmarkInterpreter)

    /**
     * Processes a single bitmap frame to find hand landmarks.
     * Supports detection of multiple hands (up to 2) for gesture recognition.
     *
     * @param originalBitmap The full-size, original bitmap from the camera.
     * @return A list of `HandLandmarkResult` objects, one for each detected hand.
     */
    fun process(originalBitmap: Bitmap): List<HandLandmarkResult> {
        val results = mutableListOf<HandLandmarkResult>()

        try {
            // Stage 1: Find ALL hand region(s) - supports multi-hand detection
            val handRegions = detectorProcessor.process(originalBitmap)

            if (handRegions.isNotEmpty()) {
                // Stage 2: Find landmarks for EACH detected hand
                for (handRegion in handRegions) {
                    val landmarkResult = landmarkProcessor.process(originalBitmap, handRegion)

                    if (landmarkResult != null) {
                        results.add(landmarkResult)
                    }
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to run QNN pipeline", e)
        }

        return results
    }
}