// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context

/**
 * The language each game runs in: the console language the core reports to it (XGetLanguage,
 * the XConfig language setting), chosen per game by title id. Ids are the console's language
 * numbering, the same as the string tables a game carries (`NativeCore.gameLanguages`).
 */
object GameLanguages {
    private const val PREFERENCES = "game-languages"

    /** No override. Resolve against the application language at launch. */
    const val DEFAULT = 0

    /** Names in their own language, by id (checked on a game's string tables, see the core's xconfig.rs) */
    private val NAMES = mapOf(
        1 to "English",
        2 to "日本語",
        3 to "Deutsch",
        4 to "Français",
        5 to "Español",
        6 to "Italiano",
        7 to "한국어",
        8 to "繁體中文",
        9 to "Português",
        10 to "简体中文",
        11 to "Polski",
        12 to "Русский",
    )

    fun name(id: Int): String = NAMES[id] ?: "Language $id"

    /** The language chosen for the game [titleId], [DEFAULT] when none was */
    fun chosen(context: Context, titleId: String): Int =
        preferences(context).getInt(titleId.uppercase(), DEFAULT)

    /** Chooses [id] for the game [titleId]; [DEFAULT] forgets the choice */
    fun choose(context: Context, titleId: String, id: Int) {
        preferences(context).edit().apply {
            if (id == DEFAULT) remove(titleId.uppercase()) else putInt(titleId.uppercase(), id)
        }.apply()
    }

    private fun preferences(context: Context) =
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)
}
