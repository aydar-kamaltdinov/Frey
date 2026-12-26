// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import dev.frey.emu.R

/** The old FPS switch also enabled CPU and GPU readings. */
internal enum class MonitoringMode(override val label: Int, override val description: Int) : ModeOption {
    OFF(R.string.monitor_off, R.string.monitor_off_hint),
    SIMPLE(R.string.monitor_simple, R.string.monitor_simple_hint),
    ADVANCED(R.string.monitor_advanced, R.string.monitor_advanced_hint);

    companion object {
        fun fromPreference(saved: String?, showFps: Boolean): MonitoringMode =
            entries.firstOrNull { it.name == saved } ?: if (showFps) ADVANCED else OFF
    }
}
