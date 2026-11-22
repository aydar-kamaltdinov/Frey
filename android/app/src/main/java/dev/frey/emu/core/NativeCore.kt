package dev.frey.emu.core

/**
 * The Rust core (`libfrey.so`, crate `frey-jni`).
 *
 * Every function that takes a descriptor takes ownership of it: pass
 * `ParcelFileDescriptor.detachFd()`, never a descriptor the app still closes.
 */
object NativeCore {
    /** `default.xex` of an extracted folder */
    const val KIND_EXECUTABLE = 0

    /** `.iso` disc image */
    const val KIND_DISC_IMAGE = 1

    /** CON/LIVE/PIRS package: Games on Demand header or XBLA */
    const val KIND_PACKAGE = 2

    init {
        System.loadLibrary("frey")
    }

    /** Library metadata record, see [dev.frey.emu.library.MetadataRecord]. */
    external fun readMetadata(fd: Int, kind: Int): ByteArray?

    /**
     * The Vulkan driver library sessions opened from now on render with (an installed
     * driver's file); null: the system driver.
     */
    external fun setVulkanDriver(path: String?)

    /** Turnip's flags (`TU_DEBUG`, comma separated; empty: none), set before a chosen driver loads. */
    external fun setTuDebug(flags: String)

    /**
     * The directory sessions opened from now on keep the Vulkan pipeline cache in (compiled
     * pipelines load from it on the next run); null: none.
     */
    external fun setPipelineCacheDirectory(path: String?)

    /** The display's refresh rate in Hz: polls for a video frame keep to it. */
    external fun setDisplayRefreshRate(hz: Int)

    /** An app vsync (Choreographer frame time [frameNanos]), [nowNanos] = System.nanoTime() in the same callback, the system's vsync period [periodNanos] (0: unknown) */
    external fun onVsync(frameNanos: Long, nowNanos: Long, periodNanos: Long)

    /** No more vsyncs come (app paused) */
    external fun onVsyncStopped()

    /**
     * Whether frames go straight into the window through a Vulkan swapchain (false: the
     * app copies each frame into the window). Takes effect at the renderer's next frame.
     */
    external fun setDirectPresent(enabled: Boolean)

    /**
     * Opens the game at [path] (dump folder, disc image or package); a handle for the calls
     * below. Throws IllegalArgumentException when it cannot be loaded.
     */
    /**
     * The kernel's log (warnings, the journal of a fault: threads, registers, last calls) goes
     * to the file at [path] from now on, emptied first; false if it could not be opened.
     */
    external fun setLogFile(path: String): Boolean

    external fun openSession(path: String): Long

    /** Runs the game for [millis] ms of real time; false once it has stopped. */
    external fun runSession(session: Long, millis: Long): Boolean

    /** Frames go to [surface] from now on (null: nowhere). Any thread. */
    external fun setSurface(session: Long, surface: android.view.Surface?)

    /**
     * The controller (pad 0): XINPUT_GAMEPAD [buttons], triggers 0..255, sticks
     * -32768..32767 with up and right positive. Any thread.
     */
    external fun setInput(
        session: Long,
        buttons: Int,
        leftTrigger: Int,
        rightTrigger: Int,
        leftX: Int,
        leftY: Int,
        rightX: Int,
        rightY: Int,
    )

    /** Frames the game presented so far. Any thread. */
    external fun framesPresented(session: Long): Long

    external fun sessionReport(session: Long): String

    /** A RenderDoc capture of the next whole frame; false unless started from RenderDoc. */
    external fun captureFrame(session: Long): Boolean

    /** The sign-in prompt the game waits on (it opened the sign-in UI): its id, 0 when none. */
    external fun signinPrompt(session: Long): Long

    /** The answer to sign-in prompt [id]: the new profile's [name], null when cancelled. */
    external fun answerSignin(session: Long, id: Long, name: String?)

    external fun closeSession(session: Long)
}
