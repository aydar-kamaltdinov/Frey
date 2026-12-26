// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import androidx.compose.ui.unit.IntSize
import org.junit.Assert.assertEquals
import org.junit.Test

class DisplayModeTest {
    @Test fun fitByDefault() {
        assertEquals(DisplayMode.FIT, DisplayMode.fromPreference(null))
        assertEquals(DisplayMode.FIT, DisplayMode.fromPreference("unknown"))
    }

    @Test fun savedChoiceTakesPrecedence() {
        for (mode in DisplayMode.entries) {
            assertEquals(mode, DisplayMode.fromPreference(mode.name))
        }
    }

    @Test fun widePhone() {
        assertEquals(IntSize(2400, 1080), DisplayMode.STRETCH.frameSize(2400, 1080))
        assertEquals(IntSize(1920, 1080), DisplayMode.FIT.frameSize(2400, 1080))
        assertEquals(IntSize(2400, 1350), DisplayMode.CROP.frameSize(2400, 1080))
    }

    @Test fun fourByThreeTablet() {
        assertEquals(IntSize(1600, 1200), DisplayMode.STRETCH.frameSize(1600, 1200))
        assertEquals(IntSize(1600, 900), DisplayMode.FIT.frameSize(1600, 1200))
        assertEquals(IntSize(2133, 1200), DisplayMode.CROP.frameSize(1600, 1200))
    }

    @Test fun matchingAspect() {
        for (mode in DisplayMode.entries) {
            assertEquals(IntSize(1920, 1080), mode.frameSize(1920, 1080))
        }
    }
}
