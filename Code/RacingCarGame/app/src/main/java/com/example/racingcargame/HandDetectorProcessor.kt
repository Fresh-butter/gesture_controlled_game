package com.example.racingcargame

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

// Data class to hold the output of Stage 1
data class HandRegion(
    val corners: Array<PointF> // The 4 rotated corners of the hand
)

// Internal data class for processing
private data class Detection(
    val box: RectF, // Bounding box in original image coordinates
    val keypoints: List<PointF>, // 7 keypoints in original image coordinates
    val score: Float
)

class HandDetectorProcessor(
    context: Context,
    private val interpreter: Interpreter
) {
    companion object {
        private const val TAG = "HandDetectorProcessor"
        private const val INPUT_SIZE = 256 // mediapipe_hand-handdetector.tflite input size
        private const val NUM_ANCHORS = 2944 // From the Python model
        private const val NUM_COORDS = 18 // 1 box (4) + 7 keypoints (14) = 18
        private const val NUM_KEYPOINTS = 7

        // --- Constants from Python scripts ---
        private const val MIN_SCORE_THRESHOLD = 0.75f // [cite: 37] - Lower threshold for 2-hand detection
        private const val NMS_IOU_THRESHOLD = 0.3f // [cite: 70]
        private const val DETECT_BOX_SCALE = 2.5f // [cite: 32, 94]
        private const val DETECT_BOX_OFFSET_XY = 0.5f // [cite: 22, 93]
        private const val WRIST_CENTER_KEYPOINT_INDEX = 0 // [cite: 89]
        private const val MIDDLE_FINDER_KEYPOINT_INDEX = 2 // [cite: 90]
        private const val ROTATION_VECTOR_OFFSET_RADS = (Math.PI / 2).toFloat() // [cite: 90]
    }

    // Anchors loaded from anchors.bin
    private val anchors: FloatBuffer

    init {
        anchors = loadAnchors(context, "anchors.bin")
    }

    /**
     * Loads the anchors.bin file from assets into a FloatBuffer.
     * The anchors file is expected to be [NUM_ANCHORS, 4] floats (xc, yc, w, h).
     */
    private fun loadAnchors(context: Context, assetName: String): FloatBuffer {
        val assetFileDescriptor = context.assets.openFd(assetName)
        val fileInputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = fileInputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        val mappedByteBuffer = fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)

        // Ensure the buffer has the expected size
        val numFloats = declaredLength / 4
        if (numFloats != (NUM_ANCHORS * 4).toLong()) {
            Log.w(TAG, "Anchor file size mismatch. Expected ${NUM_ANCHORS * 4} floats, got $numFloats")
        }

        val floatBuffer = mappedByteBuffer.order(ByteOrder.nativeOrder()).asFloatBuffer()
        fileInputStream.close()
        return floatBuffer
    }

    /**
     * Main processing function for this stage.
     * Takes a camera bitmap and returns a list of rotated regions for the landmark model.
     * Supports detection of multiple hands (required for 2-hand gesture recognition).
     */
    fun process(originalBitmap: Bitmap): List<HandRegion> {
        // 1. Pre-process: Translate resize_pad from image_processing.py [cite: 65, 238]
        val (paddedBitmap, scale, padding) = resizeAndPad(originalBitmap, INPUT_SIZE, INPUT_SIZE)

        // 2. Convert Bitmap to model input (ByteBuffer)
        val inputBuffer = bitmapToFloatBuffer(paddedBitmap)

        // 3. Define model outputs
        // Output 0: Box coordinates [1, 2944, 18]
        val rawBoxes = ByteBuffer.allocateDirect(1 * NUM_ANCHORS * NUM_COORDS * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        // Output 1: Box scores [1, 2944, 1]
        val rawScores = ByteBuffer.allocateDirect(1 * NUM_ANCHORS * 1 * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()

        val outputs = mapOf(
            0 to rawBoxes,
            1 to rawScores
        )

        // 4. Run Inference
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

        // 5. Post-process: Decode, Denormalize, and Filter
        rawBoxes.rewind()
        rawScores.rewind()
        anchors.rewind()

        val detections = decodeDetections(
            rawBoxes,
            rawScores,
            scale,
            padding,
            originalBitmap.width,
            originalBitmap.height
        )

        // 6. Non-Maximal Suppression [cite: 70]
        val bestDetections = nonMaxSuppression(detections, NMS_IOU_THRESHOLD)

        if (bestDetections.isEmpty()) {
            return emptyList()
        }

        // 7. Compute ROI for ALL detected hands (support 2-hand recognition) [cite: 57]
        // Process all detections to support multi-hand tracking (required for game)
        return bestDetections.map { detection ->
            computeHandRegion(detection)
        }
    }

    /**
     * [cite_start]Translates `resize_pad` from `image_processing.py` [cite: 238]
     * Resizes a bitmap to fit within [dstWidth, dstHeight] while maintaining
     * aspect ratio, then pads the result to be [dstWidth, dstHeight].
     */
    private fun resizeAndPad(
        bitmap: Bitmap,
        dstWidth: Int,
        dstHeight: Int
    ): Triple<Bitmap, Float, Pair<Int, Int>> {
        val height = bitmap.height
        val width = bitmap.width

        val hRatio = dstHeight.toFloat() / height
        val wRatio = dstWidth.toFloat() / width
        val scale = min(hRatio, wRatio)

        val newHeight = floor(height * scale).toInt()
        val newWidth = floor(width * scale).toInt()

        val scaledBitmap = Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)

        val padTop = (dstHeight - newHeight) / 2
        val padLeft = (dstWidth - newWidth) / 2

        val paddedBitmap = Bitmap.createBitmap(dstWidth, dstHeight, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(paddedBitmap)
        canvas.drawBitmap(scaledBitmap, padLeft.toFloat(), padTop.toFloat(), null)

        scaledBitmap.recycle()

        // Returns (padded image, scale factor, (padLeft, padTop))
        return Triple(paddedBitmap, scale, Pair(padLeft, padTop))
    }

    /**
     * Converts a 256x256 ARGB Bitmap into a 1x256x256x3 FloatBuffer (normalized to [0, 1]).
     */
    private fun bitmapToFloatBuffer(bitmap: Bitmap): ByteBuffer {
        val imageSize = INPUT_SIZE
        val inputBuffer = ByteBuffer.allocateDirect(1 * imageSize * imageSize * 3 * 4)
        inputBuffer.order(ByteOrder.nativeOrder())

        val intValues = IntArray(imageSize * imageSize)
        bitmap.getPixels(intValues, 0, imageSize, 0, 0, imageSize, imageSize)

        for (i in 0 until (imageSize * imageSize)) {
            val pixel = intValues[i]
            inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255.0f) // Red
            inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255.0f)  // Green
            inputBuffer.putFloat((pixel and 0xFF) / 255.0f)          // Blue
        }
        inputBuffer.rewind()
        return inputBuffer
    }

    /**
     * [cite_start]Translates `decode_preds_from_anchors` [cite: 69] [cite_start]and `denormalize_coordinates` [cite: 74]
     *
     * Decodes raw model output into a list of Detections.
     */
    private fun decodeDetections(
        rawBoxes: FloatBuffer,
        rawScores: FloatBuffer,
        scale: Float,
        padding: Pair<Int, Int>,
        originalWidth: Int,
        originalHeight: Int
    ): List<Detection> {
        val detections = mutableListOf<Detection>()
        val (padLeft, padTop) = padding
        val inputSize = INPUT_SIZE.toFloat()

        for (i in 0 until NUM_ANCHORS) {
            val score = rawScores.get(i)
            if (score < MIN_SCORE_THRESHOLD) {
                continue
            }

            // Get anchor
            val anchorX = anchors.get(i * 4 + 0) * inputSize
            val anchorY = anchors.get(i * 4 + 1) * inputSize
            val anchorW = anchors.get(i * 4 + 2) * inputSize
            val anchorH = anchors.get(i * 4 + 3) * inputSize

            // Get raw box coords
            val boxBase = i * NUM_COORDS
            var xc = rawBoxes.get(boxBase + 0)
            var yc = rawBoxes.get(boxBase + 1)
            var w = rawBoxes.get(boxBase + 2)
            var h = rawBoxes.get(boxBase + 3)

            // Decode box [cite: 69]
            xc = xc / inputSize * anchorW + anchorX
            yc = yc / inputSize * anchorH + anchorY
            w = w / inputSize * anchorW
            h = h / inputSize * anchorH

            // Convert to xyxy (in 256x256 space)
            val xMin = xc - w / 2f
            val yMin = yc - h / 2f
            val xMax = xc + w / 2f
            val yMax = yc + h / 2f

            // Denormalize to original image coordinates [cite: 74]
            // ((coord * img_size) - pad) / scale
            val originalXMin = (xMin - padLeft) / scale
            val originalYMin = (yMin - padTop) / scale
            val originalXMax = (xMax - padLeft) / scale
            val originalYMax = (yMax - padTop) / scale

            // Clip to image boundaries
            val finalXMin = max(0f, originalXMin)
            val finalYMin = max(0f, originalYMin)
            val finalXMax = min(originalWidth.toFloat(), originalXMax)
            val finalYMax = min(originalHeight.toFloat(), originalYMax)

            val box = RectF(finalXMin, finalYMin, finalXMax, finalYMax)

            // Decode keypoints [cite: 69]
            val keypoints = mutableListOf<PointF>()
            for (j in 0 until NUM_KEYPOINTS) {
                // Keypoints start at index 4 of the coord array (2 * 2)
                var kx = rawBoxes.get(boxBase + 4 + (j * 2) + 0)
                var ky = rawBoxes.get(boxBase + 4 + (j * 2) + 1)

                // Decode
                kx = kx / inputSize * anchorW + anchorX
                ky = ky / inputSize * anchorH + anchorY

                // Denormalize
                val originalKx = (kx - padLeft) / scale
                val originalKy = (ky - padTop) / scale

                keypoints.add(PointF(originalKx, originalKy))
            }

            detections.add(Detection(box, keypoints, score))
        }
        return detections
    }

    /**
     * [cite_start]Translates `batched_nms` from `bounding_box_processing.py` [cite: 70]
     */
    private fun nonMaxSuppression(detections: List<Detection>, iouThreshold: Float): List<Detection> {
        val sortedDetections = detections.sortedByDescending { it.score }
        val selectedDetections = mutableListOf<Detection>()
        val suppressed = BooleanArray(sortedDetections.size)

        for (i in sortedDetections.indices) {
            if (suppressed[i]) continue
            selectedDetections.add(sortedDetections[i])

            for (j in (i + 1) until sortedDetections.size) {
                if (suppressed[j]) continue
                val iou = calculateIoU(sortedDetections[i].box, sortedDetections[j].box)
                if (iou >= iouThreshold) {
                    suppressed[j] = true
                }
            }
        }
        return selectedDetections
    }

    private fun calculateIoU(box1: RectF, box2: RectF): Float {
        val xA = max(box1.left, box2.left)
        val yA = max(box1.top, box2.top)
        val xB = min(box1.right, box2.right)
        val yB = min(box1.bottom, box2.bottom)

        val interArea = max(0f, xB - xA) * max(0f, yB - yA)
        val box1Area = (box1.right - box1.left) * (box1.bottom - box1.top)
        val box2Area = (box2.right - box2.left) * (box2.bottom - box2.top)

        val iou = interArea / (box1Area + box2Area - interArea)
        return if (iou.isNaN()) 0f else iou
    }

    /**
     * [cite_start]Translates `_compute_object_roi` from `app.py` [cite: 57, 89-95]
     * Calculates the 4-corner rotated region of interest for the landmark model.
     */
    private fun computeHandRegion(detection: Detection): HandRegion {
        // Get keypoints for rotation vector
        val wrist = detection.keypoints[WRIST_CENTER_KEYPOINT_INDEX]
        val middleFinger = detection.keypoints[MIDDLE_FINDER_KEYPOINT_INDEX]

        // Compute rotation
        val rotation = QnnHandUtils.computeVectorRotation(wrist, middleFinger, ROTATION_VECTOR_OFFSET_RADS)

        // Get box center and size
        val xc = detection.box.centerX()
        val yc = detection.box.centerY()
        var w = detection.box.width()
        var h = detection.box.height()

        // Apply directional offset [cite: 93]
        val center = PointF(xc, yc)
        QnnHandUtils.applyDirectionalBoxOffset(DETECT_BOX_OFFSET_XY * w, wrist, middleFinger, center)

        // Apply scaling [cite: 94]
        w *= DETECT_BOX_SCALE
        h *= DETECT_BOX_SCALE

        //Compute 4 corners [cite: 94]
        val corners = QnnHandUtils.computeBoxCornersWithRotation(center.x, center.y, w, h, rotation)

        return HandRegion(corners)
    }
}