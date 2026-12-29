// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import dev.frey.emu.core.NativeCore
import org.junit.Assert.assertEquals
import org.junit.Test

class GameScannerTest {
    @Test
    fun discFilesUseTheLastExtensionAndKeepTheRestOfTheName() {
        for (extension in listOf("zar", "ZAR", "ZaR")) {
            assertEquals(
                NativeCore.KIND_ZARCHIVE to "Game.Disc 2",
                GameScanner.classifyFile("Game.Disc 2.$extension", "Games"),
            )
        }
        assertEquals(NativeCore.KIND_DISC_IMAGE to "Game.zar", GameScanner.classifyFile("Game.zar.ISO", "Games"))
    }

    @Test
    fun otherFilesStillUseThePackageReaderAndFolderName() {
        for (name in listOf("Game.zar.bak", "Gamezar", "00007000")) {
            assertEquals(NativeCore.KIND_PACKAGE to "Games", GameScanner.classifyFile(name, "Games"))
        }
    }
}
