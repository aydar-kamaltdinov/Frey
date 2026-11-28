// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context
import androidx.core.content.edit

/** App options chosen in the settings dialog; read when a game starts. */
class AppSettings(context: Context) {
    private val prefs = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)

    /** The frame rate over the game. */
    var showFps: Boolean
        get() = prefs.getBoolean(SHOW_FPS, true)
        set(value) = prefs.edit { putBoolean(SHOW_FPS, value) }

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

    private companion object {
        const val PREFERENCES = "settings"
        const val TU_DEBUG = "tu_debug"
        const val VULKAN_DRIVER = "vulkan_driver"
        const val SHOW_FPS = "show_fps"
        const val SHOW_REPORT = "show_report"
    }
}
