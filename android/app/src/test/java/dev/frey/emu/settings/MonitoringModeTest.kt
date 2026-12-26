// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import org.junit.Assert.assertEquals
import org.junit.Test

class MonitoringModeTest {
    @Test fun preservesLegacySwitch() {
        assertEquals(MonitoringMode.OFF, MonitoringMode.fromPreference(null, false))
        assertEquals(MonitoringMode.ADVANCED, MonitoringMode.fromPreference(null, true))
    }

    @Test fun explicitModeOverridesLegacySwitch() {
        for (mode in MonitoringMode.entries) {
            assertEquals(mode, MonitoringMode.fromPreference(mode.name, true))
            assertEquals(mode, MonitoringMode.fromPreference(mode.name, false))
        }
    }
}
