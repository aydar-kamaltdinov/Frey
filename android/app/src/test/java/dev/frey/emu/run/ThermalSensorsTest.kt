// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ThermalSensorsTest {
    @get:Rule val folder = TemporaryFolder()

    private fun zone(number: Int, type: String, raw: String): File {
        val dir = folder.newFolder("thermal_zone$number")
        dir.resolve("type").writeText("$type\n")
        return dir.resolve("temp").apply { writeText(raw) }
    }

    @Test
    fun samplesHottestCpuAndPrefersAdrenoSensor() {
        zone(0, "cpu-0-0-0", "34000")
        val core = zone(1, "cpuss-1-0", "36500\n")
        zone(2, "gpuss-0", "32100")
        zone(3, "battery", "88000")
        val kgsl = folder.newFile("adreno")
        kgsl.writeText("40000")
        val sensors = ThermalSensors(folder.root, kgsl)
        assertEquals(Temperatures(37, 40), sensors.read())
        core.delete()
        kgsl.writeText("-273000")
        assertEquals(Temperatures(34, 32), sensors.read())
    }

    @Test
    fun unknownReadingsAreNotReportedAsTemperatures() {
        zone(0, "cpu", "0")
        zone(1, "gpu", "invalid")
        zone(2, "skin", "32000")
        val sensors = ThermalSensors(folder.root, folder.root.resolve("missing"))
        assertEquals("CPU —  GPU —  BAT —", sensors.read().label())
        assertEquals("CPU —  GPU —  BAT 36°C", sensors.read(batteryCelsius(356)).label())
    }

    @Test
    fun batteryUsesTenthsAndRejectsMissingValues() {
        assertEquals(34, batteryCelsius(342))
        assertEquals(0, batteryCelsius(0))
        assertEquals(-4, batteryCelsius(-40))
        assertEquals(null, batteryCelsius(null))
        assertEquals(null, batteryCelsius(Int.MIN_VALUE))
        assertEquals(null, batteryCelsius(34000))
    }
}
