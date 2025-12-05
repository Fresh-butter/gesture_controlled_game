package com.example.racingcargame

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.SurfaceHolder
import android.view.SurfaceView
import kotlin.random.Random
import kotlin.math.max
import kotlin.math.min

class GameView(context: Context, attrs: AttributeSet?) : SurfaceView(context, attrs), SurfaceHolder.Callback {

    private val thread = GameThread(holder, this)
    private val paint = Paint()
    private var screenWidth = 0
    private var lastLaneChangeTime = 0L
    private val laneChangeCooldown = 300L // milliseconds
    private var screenHeight = 0

    // Road and lane info
    private var lanePositions = FloatArray(3)
    private var carLane = 1
    var carX = 0f
    var carY = 0f

    // Physics & Dynamics
    var speed = 0f
    val maxSpeed = 2500f
    private val accelerationRate = 1200f
    private val brakingRate = 3000f
    private val DRAG_COEFFICIENT = 0.0008f
    private val LATERAL_MOVE_SPEED = 6f

    // Continuous control flags
    private var accelerating = false
    private var braking = false
    private var turningLeft = false
    private var turningRight = false

    // Infinite scrolling
    private var offsetY = 0f

    // Line Drawing Objects
    private val roadLinePaint = Paint().apply {
        color = Color.WHITE
        strokeWidth = 10f
        style = Paint.Style.STROKE
    }
    private val dashEffect = floatArrayOf(20f, 40f)
    private val centerLinePaint = Paint().apply {
        color = Color.YELLOW
        strokeWidth = 8f
        pathEffect = DashPathEffect(dashEffect, 0f)
    }

    // Bitmaps
    private val carBitmap: Bitmap = BitmapFactory.decodeResource(resources, R.drawable.car)
        .let {
            val targetWidth = max(100, it.width / 3)
            val targetHeight = max(160, it.height / 3)
            Bitmap.createScaledBitmap(it, targetWidth, targetHeight, true)
        }

    private val treeBitmap: Bitmap = BitmapFactory.decodeResource(resources, R.drawable.tree)
        .let { Bitmap.createScaledBitmap(it, 80, 80, true) }

    // Trees
    private val trees = mutableListOf<Tree>()

    init {
        holder.addCallback(this)
    }

    // Helper: recalc layout/positions when surface size is known
    private fun recalcLayout(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return

        screenWidth = width
        screenHeight = height

        // keep same lane layout (3 lanes visible)
        lanePositions[0] = screenWidth / 4f
        lanePositions[1] = screenWidth / 2f
        lanePositions[2] = 3 * screenWidth / 4f

        // ensure carLane index is valid
        val idx = carLane.coerceIn(0, 2)
        carX = lanePositions[idx]

        // place car at a visible vertical position (65% down the screen)
        val preferredY = screenHeight * 0.65f
        // clamp so car always fully visible
        val halfCarH = carBitmap.height / 2f
        carY = preferredY.coerceIn(halfCarH + 8f, screenHeight - halfCarH - 8f)

        // initialize / reposition trees to match new bounds
        val roadLeft = lanePositions[0] - (lanePositions[1] - lanePositions[0]) * 1.5f
        val roadRight = lanePositions[2] + (lanePositions[1] - lanePositions[0]) * 1.5f

        if (trees.isEmpty()) {
            for (i in 0 until 20) {
                val x = if (i % 2 == 0)
                    Random.nextFloat() * (roadLeft - treeBitmap.width)
                else
                    roadRight + Random.nextFloat() * (screenWidth - roadRight - treeBitmap.width)
                trees.add(Tree(x, Random.nextFloat() * screenHeight))
            }
        } else {
            // keep existing trees but move them into new bounds if they are outside
            for (tree in trees) {
                if (tree.x < roadLeft || tree.x > roadRight) {
                    tree.x = if (Random.nextBoolean())
                        Random.nextFloat() * (roadLeft - treeBitmap.width)
                    else
                        roadRight + Random.nextFloat() * (screenWidth - roadRight - treeBitmap.width)
                }
                // keep y within new height
                tree.y = (tree.y % screenHeight + screenHeight) % screenHeight
            }
        }
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        // When the surface is created we may not yet have correct measured width/height,
        // but width/height often are available; recalcLayout will handle it when available.
        if (width > 0 && height > 0) {
            recalcLayout(width, height)
        }

        // start thread safely
        thread.running = true
        if (!thread.isAlive) thread.start()
    }

    // Handles orientation change / size changes
    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        recalcLayout(width, height)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        var retry = true
        thread.running = false
        while (retry) {
            try {
                thread.join()
                retry = false
            } catch (e: InterruptedException) {
            }
        }
    }

    fun update(deltaTime: Float) {
        var acceleration = 0f
        if (accelerating) acceleration += accelerationRate
        if (braking) acceleration -= brakingRate

        val dragForce = speed * speed * DRAG_COEFFICIENT
        acceleration = if (speed > 0) acceleration - dragForce else acceleration

        speed += acceleration * deltaTime
        speed = max(0f, min(speed, maxSpeed))

        val dashSpeed = speed / 10f
        offsetY += dashSpeed * deltaTime
        if (offsetY > dashEffect.sum()) offsetY -= dashEffect.sum()
        centerLinePaint.pathEffect = DashPathEffect(dashEffect, offsetY)
        roadLinePaint.pathEffect = DashPathEffect(dashEffect, offsetY)

        val roadLeft = lanePositions[0] - (lanePositions[1] - lanePositions[0]) * 1.5f
        val roadRight = lanePositions[2] + (lanePositions[1] - lanePositions[0]) * 1.5f
        for (tree in trees) {
            tree.y += speed * deltaTime * 1.5f
            if (tree.y > screenHeight) {
                tree.y = -treeBitmap.height.toFloat()
                tree.x = if (Random.nextBoolean())
                    Random.nextFloat() * (roadLeft - treeBitmap.width)
                else
                    roadRight + Random.nextFloat() * (screenWidth - roadRight - treeBitmap.width)
            }
        }

        val now = System.currentTimeMillis()
        if (turningLeft && now - lastLaneChangeTime > laneChangeCooldown) {
            carLane = max(0, carLane - 1)
            lastLaneChangeTime = now
        }
        if (turningRight && now - lastLaneChangeTime > laneChangeCooldown) {
            carLane = min(2, carLane + 1)
            lastLaneChangeTime = now
        }

        val idx = carLane.coerceIn(0, 2)
        val targetX = lanePositions[idx]
        carX += (targetX - carX) * LATERAL_MOVE_SPEED * deltaTime

        // ensure carY remains visible (defensive)
        val halfCarH = carBitmap.height / 2f
        carY = carY.coerceIn(halfCarH + 8f, screenHeight - halfCarH - 8f)
    }

    override fun draw(canvas: Canvas) {
        // fallback: if screen dims weren't set yet, use canvas size to initialize
        if (screenWidth == 0 || screenHeight == 0) {
            recalcLayout(canvas.width, canvas.height)
        }

        canvas.drawColor(Color.rgb(20, 20, 25))

        val roadLeft = lanePositions[0] - (lanePositions[1] - lanePositions[0]) * 1.5f
        val roadRight = lanePositions[2] + (lanePositions[1] - lanePositions[0]) * 1.5f
        val roadGradient = LinearGradient(
            0f, 0f, 0f, screenHeight.toFloat(),
            intArrayOf(Color.BLACK, Color.DKGRAY, Color.GRAY, Color.WHITE),
            floatArrayOf(0f, 0.4f, 0.8f, 1f),
            Shader.TileMode.CLAMP
        )
        paint.shader = roadGradient
        canvas.drawRect(roadLeft, 0f, roadRight, screenHeight.toFloat(), paint)
        paint.shader = null

        roadLinePaint.pathEffect = null
        canvas.drawLine(roadLeft, 0f, roadLeft, screenHeight.toFloat(), roadLinePaint)
        canvas.drawLine(roadRight, 0f, roadRight, screenHeight.toFloat(), roadLinePaint)

        val centerLineX = lanePositions[1]
        canvas.drawLine(centerLineX, 0f, centerLineX, screenHeight.toFloat(), centerLinePaint)

        canvas.drawLine(lanePositions[0], 0f, lanePositions[0], screenHeight.toFloat(), roadLinePaint)
        canvas.drawLine(lanePositions[2], 0f, lanePositions[2], screenHeight.toFloat(), roadLinePaint)

        for (tree in trees) {
            val scale = 0.3f + 0.7f * (tree.y / screenHeight)
            val scaledWidth = treeBitmap.width * scale
            val scaledHeight = treeBitmap.height * scale
            val treeRect = RectF(
                tree.x - scaledWidth / 2, tree.y - scaledHeight / 2,
                tree.x + scaledWidth / 2, tree.y + scaledHeight / 2
            )
            canvas.drawBitmap(treeBitmap, null, treeRect, null)
        }

        // final clamp to guarantee car visible
        val halfCarH = carBitmap.height / 2f
        carY = carY.coerceIn(halfCarH + 8f, screenHeight - halfCarH - 8f)

        val carRect = RectF(
            carX - carBitmap.width / 2,
            carY - carBitmap.height / 2,
            carX + carBitmap.width / 2,
            carY + carBitmap.height / 2        )
        canvas.drawBitmap(carBitmap, null, carRect, null)
    }    fun startAccelerating(pressed: Boolean) { accelerating = pressed }
    fun startBraking(pressed: Boolean) { braking = pressed }
    fun startTurningLeft(pressed: Boolean) { turningLeft = pressed }
    fun startTurningRight(pressed: Boolean) { turningRight = pressed }
    fun moveLeft() { carLane = max(0, carLane - 1) }
    fun moveRight() { carLane = min(2, carLane + 1) }
    
    fun pauseGame() {
        thread.pauseGame()
    }
    
    fun resumeGame() {
        thread.resumeGame()
    }

    data class Tree(var x: Float, var y: Float)

    inner class GameThread(private val surfaceHolder: SurfaceHolder, private val gameView: GameView) : Thread() {
        var running = false
        private var paused = false
        private var lastTime = System.nanoTime()
        
        fun pauseGame() {
            paused = true
        }
        
        fun resumeGame() {
            paused = false
            lastTime = System.nanoTime() // Reset time to avoid large delta
        }
        
        override fun run() {
            while (running) {
                if (paused) {
                    // When paused, just sleep and skip game updates
                    try {
                        Thread.sleep(100)
                    } catch (e: InterruptedException) {
                        e.printStackTrace()
                    }
                    continue
                }
                
                val now = System.nanoTime()
                val deltaTime = (now - lastTime) / 1_000_000_000f
                lastTime = now

                gameView.update(deltaTime)

                val canvas = surfaceHolder.lockCanvas()
                if (canvas != null) {
                    synchronized(surfaceHolder) { gameView.draw(canvas) }
                    surfaceHolder.unlockCanvasAndPost(canvas)
                }
            }
        }
    }
}
