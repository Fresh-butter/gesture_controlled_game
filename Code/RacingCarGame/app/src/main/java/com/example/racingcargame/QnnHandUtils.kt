package com.example.racingcargame

import android.graphics.Matrix
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

// A simple data class to make point manipulation easier
data class PointF(var x: Float, var y: Float)

/**
 * A static utility object that translates the Python processing functions
 * from bounding_box_processing.py and image_processing.py into Kotlin.
 */
object QnnHandUtils {

    /**
     * Translates `compute_vector_rotation` from `image_processing.py`
    [cite_start]* [cite: 295]
     */
    fun computeVectorRotation(start: PointF, end: PointF, offsetRads: Float): Float {
        val angle = atan2(start.y - end.y, start.x - end.x)
        return (angle - offsetRads)
    }

    /**
     * Translates `apply_directional_box_offset` from `bounding_box_processing.py`
    [cite_start]* [cite: 203]
     * Note: This function modifies the center PointF in-place.
     */
    fun applyDirectionalBoxOffset(
        offset: Float,
        vecStart: PointF,
        vecEnd: PointF,
        center: PointF
    ) {
        val xLen = vecEnd.x - vecStart.x
        val yLen = vecEnd.y - vecStart.y
        val vecLen = sqrt(xLen * xLen + yLen * yLen)

        if (vecLen > 0) { // Avoid division by zero
            center.x += offset * (xLen / vecLen)
            center.y += offset * (yLen / vecLen)
        }
    }

    /**
     * Translates `compute_box_corners_with_rotation` from `bounding_box_processing.py`
    [cite_start]* [cite: 172]
     * Returns a list of 4 (x, y) points.
     */
    fun computeBoxCornersWithRotation(
        xc: Float,
        yc: Float,
        w: Float,
        h: Float,
        theta: Float
    ): Array<PointF> {
        val cosTheta = cos(theta)
        val sinTheta = sin(theta)

        // Unit square points: [-1, -1], [-1, 1], [1, -1], [1, 1]
        // Scaled by w/2 and h/2
        val halfW = w / 2
        val halfH = h / 2

        val points = arrayOf(
            PointF(-halfW, -halfH), // Top-left in unit space
            PointF(-halfW,  halfH), // Bottom-left
            PointF( halfW, -halfH), // Top-right
            PointF( halfW,  halfH)  // Bottom-right
        )

        val rotatedPoints = Array(4) { PointF(0f, 0f) }

        for (i in 0..3) {
            val x = points[i].x
            val y = points[i].y

            // Apply rotation (R @ points)
            val rotatedX = x * cosTheta - y * sinTheta
            val rotatedY = x * sinTheta + y * cosTheta

            // Translate to center ( + torch.stack((xc, yc), dim=1) )
            rotatedPoints[i].x = rotatedX + xc
            rotatedPoints[i].y = rotatedY + yc
        }

        // Python returns (top left, bottom left, top right, bottom right)
        // Let's match that order.
        // Original points were: [[-1, -1], [-1, 1], [1, -1], [1, 1]] (if w/2 and h/2 are 1)
        // The python code used points: [[-1, -1, 1, 1], [-1, 1, -1, 1]]
        // Which corresponds to points: (-1, -1), (-1, 1), (1, -1), (1, 1)
        // Our order [0, 1, 2, 3] matches this.

        // The Python code's desired output corners are:
        // (top left, bottom left, top right, bottom right)
        // Our 'points' array is:
        // [0] = (-w/2, -h/2) -> Top-left corner of the box
        // [1] = (-w/2,  h/2) -> Bottom-left corner
        // [2] = ( w/2, -h/2) -> Top-right corner
        // [3] = ( w/2,  h/2) -> Bottom-right corner
        // The Python script seems to use (top left, bottom left, top right) for the affine transform. [cite: 183]
        // Let's return the 4 corners in that order.

        return arrayOf(rotatedPoints[0], rotatedPoints[1], rotatedPoints[2], rotatedPoints[3])
    }

    /**
     * Translates `compute_box_affine_crop_resize_matrix` from `bounding_box_processing.py`
    [cite_start]* [cite: 182]
     * This uses Android's Matrix.setPolyToPoly to replicate cv2.getAffineTransform
     */
    fun computeBoxAffineCropResizeMatrix(
        boxCorners: Array<PointF>,
        outputWidth: Int,
        outputHeight: Int
    ): Matrix {
        // Python version uses 3 points: (top left, bottom left, top right) [cite: 183]
        val srcPoints = floatArrayOf(
            boxCorners[0].x, boxCorners[0].y, // Top-left
            boxCorners[1].x, boxCorners[1].y, // Bottom-left
            boxCorners[2].x, boxCorners[2].y  // Top-right
        )

        // Destination points in the 256x256 landmark model input space
        // [0, 0], [0, output_image_size[1] - 1], [output_image_size[0] - 1, 0]
        val dstPoints = floatArrayOf(
            0f, 0f,                                 // Top-left
            0f, (outputHeight - 1).toFloat(),       // Bottom-left
            (outputWidth - 1).toFloat(), 0f        // Top-right
        )

        val matrix = Matrix()
        // Map 3 source points to 3 destination points
        matrix.setPolyToPoly(srcPoints, 0, dstPoints, 0, 3)
        return matrix
    }

    /**
     * Helper to replicate `cv2.invertAffineTransform`
    [cite_start]* [cite: 113]
     */
    fun invertAffineMatrix(matrix: Matrix): Matrix {
        val invertedMatrix = Matrix()
        matrix.invert(invertedMatrix)
        return invertedMatrix
    }

    /**
     * Translates `apply_affine_to_coordinates` from `image_processing.py`
    [cite_start]* [cite: 290]
     */
    fun applyAffineToPoints(points: FloatArray, matrix: Matrix): FloatArray {
        // Matrix.mapPoints modifies the array in-place
        val transformedPoints = points.copyOf()
        matrix.mapPoints(transformedPoints)
        return transformedPoints
    }
}