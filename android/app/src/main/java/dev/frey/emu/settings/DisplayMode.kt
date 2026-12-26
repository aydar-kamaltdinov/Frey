// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import androidx.compose.ui.unit.IntSize
import dev.frey.emu.R
import kotlin.math.roundToInt

// Match the HDMI mode reported by core/crates/system/src/kernel/video.rs.
// Only the view changes size. The swapchain always keeps the same buffer dimensions.
internal const val SCANOUT_WIDTH = 1280
internal const val SCANOUT_HEIGHT = 720

enum class DisplayMode(override val label: Int, override val description: Int) : ModeOption {
    STRETCH(R.string.pref_stretch, R.string.pref_stretch_hint),
    FIT(R.string.pref_fit, R.string.pref_fit_hint),
    CROP(R.string.pref_crop, R.string.pref_crop_hint);

    companion object {
        internal fun fromPreference(saved: String?): DisplayMode =
            entries.firstOrNull { it.name == saved } ?: FIT
    }

    internal fun frameSize(width: Int, height: Int): IntSize {
        if (this == STRETCH) return IntSize(width, height)
        val horizontal = width.toDouble() / SCANOUT_WIDTH
        val vertical = height.toDouble() / SCANOUT_HEIGHT
        val scale = if (this == FIT) minOf(horizontal, vertical) else maxOf(horizontal, vertical)
        return IntSize((scale * SCANOUT_WIDTH).roundToInt(), (scale * SCANOUT_HEIGHT).roundToInt())
    }
}
