// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context
import androidx.core.content.edit

/** App options chosen in the settings dialog; read when a game starts. */
class AppSettings(context: Context) {
    private val prefs = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)

    var language: AppLanguage
        get() = AppLanguage.fromTag(prefs.getString(LANGUAGE, null) ?: java.util.Locale.getDefault().language)
        set(value) = prefs.edit { putString(LANGUAGE, value.tag) }

    var displayMode: DisplayMode
        get() = DisplayMode.fromPreference(prefs.getString(DISPLAY_MODE, null))
        set(value) = prefs.edit { putString(DISPLAY_MODE, value.name) }

    internal var monitoring: MonitoringMode
        get() = MonitoringMode.fromPreference(
            prefs.getString(MONITORING, null),
            prefs.getBoolean(SHOW_FPS, true),
        )
        set(value) = prefs.edit { putString(MONITORING, value.name) }

    /** The core's report (frames, CPU rate, missing features) over the game. */
    var showReport: Boolean
        get() = prefs.getBoolean(SHOW_REPORT, false)
        set(value) = prefs.edit { putBoolean(SHOW_REPORT, value) }

    /** The installed Vulkan driver games render with ([Drivers] id); null or empty: the system's. */
    var vulkanDriver: String?
        get() = prefs.getString(VULKAN_DRIVER, null)
        set(value) = prefs.edit { putString(VULKAN_DRIVER, value) }

    /** Turnip's own flags (`TU_DEBUG`, comma separated, e.g. `gmem,nolrz`), set before a chosen driver loads. */
    var tuDebug: String
        get() = prefs.getString(TU_DEBUG, "").orEmpty()
        set(value) = prefs.edit { putString(TU_DEBUG, value) }

    var synchronousJit: Boolean
        get() = prefs.getBoolean(SYNCHRONOUS_JIT, false)
        set(value) = prefs.edit { putBoolean(SYNCHRONOUS_JIT, value) }

    /** Frames the run menu's "Record frames" records after its snapshot (one of [RECORDED_FRAMES_CHOICES]). */
    var recordedFrames: Int
        get() = prefs.getInt(RECORDED_FRAMES, DEFAULT_RECORDED_FRAMES)
        set(value) = prefs.edit { putInt(RECORDED_FRAMES, value) }

    companion object {
        /** The frame counts the settings offer for a recording: short ones stay small to pull */
        val RECORDED_FRAMES_CHOICES = listOf(8, 30, 60, 120, 300)
        const val DEFAULT_RECORDED_FRAMES = 30
        private const val RECORDED_FRAMES = "recorded_frames"
        private const val LANGUAGE = "app_language"
        private const val PREFERENCES = "settings"
        private const val TU_DEBUG = "tu_debug"
        private const val VULKAN_DRIVER = "vulkan_driver"
        private const val SYNCHRONOUS_JIT = "synchronous_jit"
        private const val DISPLAY_MODE = "display_mode"
        private const val MONITORING = "monitoring"
        private const val SHOW_FPS = "show_fps"
        private const val SHOW_REPORT = "show_report"
    }
}
