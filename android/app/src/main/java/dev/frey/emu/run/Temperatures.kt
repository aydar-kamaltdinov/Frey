// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import java.io.File
import java.io.IOException
import kotlin.math.roundToInt

internal data class Temperatures(val cpu: Int?, val gpu: Int?) {
    fun label(): String = "CPU ${degrees(cpu)}  GPU ${degrees(gpu)}"

    private fun degrees(value: Int?) = value?.let { "$it°C" } ?: "—"
}

/** Read only named CPU/GPU sensors. Access to sysfs depends on the device firmware. */
internal class ThermalSensors(
    root: File = File("/sys/class/thermal"),
    private val kgsl: File = File("/sys/class/kgsl/kgsl-3d0/temp"),
) {
    private val cpu = mutableListOf<File>()
    private val gpu = mutableListOf<File>()

    init {
        val zones = try {
            root.listFiles()
        } catch (_: SecurityException) {
            null
        }
        for (zone in zones.orEmpty()) {
            if (!zone.name.startsWith("thermal_zone")) continue
            val type = zone.resolve("type").line()?.lowercase() ?: continue
            val temp = zone.resolve("temp")
            when {
                type.startsWith("cpu") -> cpu.add(temp)
                type.startsWith("gpu") -> gpu.add(temp)
            }
        }
    }

    fun read() = Temperatures(
        cpu.hottest(),
        kgsl.celsius() ?: gpu.hottest(),
    )

    private fun List<File>.hottest() = mapNotNull { it.celsius() }.maxOrNull()

    // Both Linux thermal zones and KGSL report millidegrees Celsius.
    private fun File.celsius() = line()?.toIntOrNull()
        ?.takeIf { it in 1_000..150_000 }
        ?.let { (it / 1000f).roundToInt() }

    private fun File.line(): String? = try {
        bufferedReader(bufferSize = 64).use { it.readLine()?.trim() }
    } catch (_: IOException) {
        null
    } catch (_: SecurityException) {
        null
    }
}
