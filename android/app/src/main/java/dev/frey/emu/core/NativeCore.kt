// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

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

    /** `.zar` disc archive */
    const val KIND_ZARCHIVE = 3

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

    /**
     * The directory sessions opened from now on keep the player's profile, its settings and the
     * games' saves in; null: none (every run starts without saves).
     */
    external fun setProfileDirectory(path: String?)

    /**
     * The DLC packages sessions opened from now on offer their game: host paths, one per line
     * (the core takes only the game's own); null: none set here.
     */
    external fun setDlcPaths(paths: String?)

    /** The console language sessions opened from now on report (1-12; 0: the default, English). */
    external fun setGameLanguage(language: Int)

    /** Whether guest threads wait for new JIT blocks in sessions opened from now on. */
    external fun setSynchronousJit(enabled: Boolean)

    /** The enhancements sessions opened from now on apply: ids, comma separated (empty: none; null: defaults). */
    external fun setEnhancements(ids: String?)

    /** Every enhancement: one line each, id, name, description and 1/0 (on by default) separated by tabs. */
    external fun enhancements(): String?

    /**
     * The languages of the game at [path] (dump folder, disc image or package): the console's
     * language ids its string tables are in. Throws IllegalArgumentException when not readable.
     */
    external fun gameLanguages(path: String): IntArray

    /** The name of the profile stored in [directory] (games sign in with it); null: none yet. */
    external fun profileName(directory: String): String?

    /** Makes the profile [name] in [directory]; whether it was stored. */
    external fun createProfile(directory: String, name: String): Boolean

    /** Renames the profile in [directory]; its saves stay. Whether it was stored. */
    external fun renameProfile(directory: String, name: String): Boolean

    /** Removes the profile in [directory] with its settings and saves; whether it is gone. */
    external fun deleteProfile(directory: String): Boolean

    /** The XUID of the profile games sign in with (16 hex digits), null without one. */
    external fun profileXuid(directory: String): String?

    /** Signs in the profile [xuid] (16 hex digits) named [name], made if it is new. */
    external fun signInProfile(directory: String, xuid: String, name: String): Boolean

    /** The display's refresh rate in Hz: polls for a video frame keep to it. */
    external fun setDisplayRefreshRate(hz: Int)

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

    /** Emulation thread only, between runs. The next run resumes this title. */
    external fun pauseSession(session: Long)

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

    /** Emulation thread only, before the final report. False records the save error in it. */
    external fun flushSessionSaves(session: Long): Boolean

    external fun sessionReport(session: Long): String

    /** A RenderDoc capture of the next whole frame; false unless started from RenderDoc. */
    external fun captureFrame(session: Long): Boolean

    /** The folder the next sessions write frame recordings into (null: none). */
    external fun setRecordingFolder(path: String?)

    /**
     * Records the guest memory and GPU registers at the next frame end and the [frames] frames
     * after it into the recording folder, for frey-replay on the Mac. Any thread.
     */
    external fun recordFrames(session: Long, frames: Int): Boolean

    /** The sign-in prompt the game waits on (it opened the sign-in UI): its id, 0 when none. */
    external fun signinPrompt(session: Long): Long

    /** The answer to sign-in prompt [id]: the new profile's [name], null when cancelled. */
    external fun answerSignin(session: Long, id: Long, name: String?)

    external fun closeSession(session: Long)
}
