// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context
import androidx.core.content.edit
import dev.frey.emu.core.NativeCore

/**
 * Enhancements: where the core deliberately does better than the console (its
 * `enhancements` list). Each is switched on or off here; the core applies the switched-on
 * ones when a game starts.
 */
object Enhancements {
    private const val PREFERENCES = "enhancements"

    /** One enhancement as the core lists it */
    data class Enhancement(val id: String, val name: String, val description: String, val onByDefault: Boolean)

    /** Every enhancement the core has (`NativeCore.enhancements`: tab separated lines) */
    val all: List<Enhancement> by lazy {
        NativeCore.enhancements().orEmpty().lines().mapNotNull { line ->
            val fields = line.split('\t')
            if (fields.size != 4) {
                null
            } else {
                Enhancement(fields[0], fields[1], fields[2], fields[3] == "1")
            }
        }
    }

    fun isOn(context: Context, enhancement: Enhancement): Boolean =
        prefs(context).getBoolean(enhancement.id, enhancement.onByDefault)

    fun setOn(context: Context, enhancement: Enhancement, on: Boolean) =
        prefs(context).edit { putBoolean(enhancement.id, on) }

    /** Tells the core which enhancements the next session applies */
    fun send(context: Context) {
        NativeCore.setEnhancements(all.filter { isOn(context, it) }.joinToString(",") { it.id })
    }

    private fun prefs(context: Context) = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
}
