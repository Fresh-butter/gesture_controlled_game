package com.example.racingcargame

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.BufferedReader
import java.io.FileInputStream
import java.io.InputStreamReader
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Handles TFLite inference for the 126-feature gesture model.
 * No changes needed here, as the input/output logic is sound.
 */
class GestureClassifier(
    context: Context,
    modelAsset: String = "gesture.tflite",
    labelsAsset: String = "labels.txt"
) {
    private val interpreter: Interpreter
    private val labels: List<String>
    private val inputShape: IntArray
    private val outputShape: IntArray

    init {
        val model = loadModelFile(context, modelAsset)
        // Use default TFLite interpreter options
        interpreter = Interpreter(model)
        labels = loadLabels(context, labelsAsset)
        inputShape = interpreter.getInputTensor(0).shape() // Should be [1, 126]
        outputShape = interpreter.getOutputTensor(0).shape() // Should be [1, numClasses]
        Log.d("GestureClassifier", "Input: ${inputShape.contentToString()}, Output: ${outputShape.contentToString()}")
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        val fd = context.assets.openFd(assetName)
        val stream = FileInputStream(fd.fileDescriptor)
        val channel = stream.channel
        return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
    }

    private fun loadLabels(context: Context, assetName: String): List<String> {
        return try {
            val reader = BufferedReader(InputStreamReader(context.assets.open(assetName)))
            reader.readLines().map { it.trim() }.filter { it.isNotEmpty() }
        } catch (e: Exception) {
            Log.e("GestureClassifier", "Could not load labels from $assetName", e)
            // Return an empty list if labels cannot be loaded
            listOf()
        }
    }

    /**
     * Classify from full 126-length feature vector (both hands, x,y,z)
     */
    fun classify(features: FloatArray): Pair<String, Float> {
        val expectedFeatures = inputShape.last()

        // Ensure the input array size matches the model's expectation (126)
        val inputArr = if (features.size == expectedFeatures) features else {
            FloatArray(expectedFeatures) { i -> if (i < features.size) features[i] else 0f }
        }

        // TFLite input requires a 2D array [1, 126]
        val input = arrayOf(inputArr)
        val outDim = outputShape.last()
        // TFLite output requires a 2D array [1, numClasses]
        val output = Array(1) { FloatArray(outDim) }

        interpreter.run(input, output)

        val scores = output[0]
        val maxIdx = scores.indices.maxByOrNull { scores[it] } ?: -1

        // Handle case where maxIdx is invalid or outside label bounds
        val label = if (maxIdx >= 0 && maxIdx < labels.size) labels[maxIdx] else "Gesture_$maxIdx"
        val confidence = if (maxIdx >= 0) scores[maxIdx] else 0f

        return Pair(label, confidence)
    }

    fun close() {
        interpreter.close()
    }
}