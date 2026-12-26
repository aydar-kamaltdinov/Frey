// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import java.io.File
import java.io.IOException
import kotlin.math.roundToInt

internal data class Temperatures(val cpu: Int?, val gpu: Int?, val battery: Int? = null) {
    fun label(): String = "CPU ${degrees(cpu)}  GPU ${degrees(gpu)}  BAT ${degrees(battery)}"

    private fun degrees(value: Int?) = value?.let { "$it°C" } ?: "—"
}

/** Android reports battery temperature in tenths of a degree, independently of sysfs access. */
internal fun batteryTemperature(context: Context): Int? = try {
    val status = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    val raw = status?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
    batteryCelsius(raw)
} catch (_: SecurityException) {
    null
}

internal fun batteryCelsius(tenths: Int?): Int? =
    tenths?.takeIf { it in -500..1000 }?.let { (it / 10f).roundToInt() }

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

    fun read(battery: Int? = null) = Temperatures(
        cpu.hottest(),
        kgsl.celsius() ?: gpu.hottest(),
        battery,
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
