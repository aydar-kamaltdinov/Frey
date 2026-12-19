// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import org.junit.Assert.assertEquals
import org.junit.Test

class AppLanguageTest {
    @Test
    fun onlyGamesWithoutOverridesFollowTheApp() {
        assertEquals(12, AppLanguage.Russian.forGame(GameLanguages.DEFAULT))
        assertEquals(1, AppLanguage.English.forGame(GameLanguages.DEFAULT))
        assertEquals(1, AppLanguage.Russian.forGame(1))
        assertEquals(12, AppLanguage.English.forGame(12))
        assertEquals(3, AppLanguage.Russian.forGame(3))
    }

    @Test
    fun unknownLocaleFallsBackToEnglish() {
        assertEquals(AppLanguage.English, AppLanguage.fromTag("de"))
        for (language in AppLanguage.entries) assertEquals(language, AppLanguage.fromTag(language.tag))
    }
}
