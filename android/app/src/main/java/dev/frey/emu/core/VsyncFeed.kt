package dev.frey.emu.core

import android.os.Build
import android.view.Choreographer

/**
 * Every app vsync goes to the core, which raises the guest's vblank on it (core
 * `display_sync`): Android's Choreographer calls back "when the application should begin
 * rendering the next frame" (NDK Choreographer reference).
 *
 * From API 33 the callback's frame data lists the coming frame timelines; the vsync period is
 * the step between two consecutive timelines' expected presentation times, as the system has
 * it (no estimate). Before API 33 only the frame time comes (period 0: the core measures it).
 * Runs on the main thread while the app is in front; [stop] tells the core the feed ended.
 */
object VsyncFeed {
    private var running = false

    private val vsyncCallback: Any? = if (Build.VERSION.SDK_INT >= 33) {
        Choreographer.VsyncCallback { data ->
            if (!running) return@VsyncCallback
            val timelines = data.frameTimelines
            val period = if (timelines.size >= 2) {
                timelines[1].expectedPresentationTimeNanos - timelines[0].expectedPresentationTimeNanos
            } else 0L
            NativeCore.onVsync(data.frameTimeNanos, System.nanoTime(), period)
            post()
        }
    } else null

    private val frameCallback = Choreographer.FrameCallback { frameTimeNanos ->
        if (!running) return@FrameCallback
        NativeCore.onVsync(frameTimeNanos, System.nanoTime(), 0L)
        post()
    }

    private fun post() {
        val choreographer = Choreographer.getInstance()
        if (Build.VERSION.SDK_INT >= 33) {
            choreographer.postVsyncCallback(vsyncCallback as Choreographer.VsyncCallback)
        } else {
            choreographer.postFrameCallback(frameCallback)
        }
    }

    /** Main thread */
    fun start() {
        if (running) return
        running = true
        post()
    }

    /** Main thread */
    fun stop() {
        if (!running) return
        running = false
        val choreographer = Choreographer.getInstance()
        if (Build.VERSION.SDK_INT >= 33) {
            choreographer.removeVsyncCallback(vsyncCallback as Choreographer.VsyncCallback)
        } else {
            choreographer.removeFrameCallback(frameCallback)
        }
        NativeCore.onVsyncStopped()
    }
}
