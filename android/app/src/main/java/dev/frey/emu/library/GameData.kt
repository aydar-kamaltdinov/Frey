// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import java.io.File
import java.io.IOException
import java.nio.file.Files
import kotlin.io.path.ExperimentalPathApi
import kotlin.io.path.deleteRecursively

/** One title's storage in kernel/user_storage.rs. A game can keep its own profile in a save. */
internal class GameData(private val profiles: File, private val xuid: String, titleId: String) {
    private val title = titleId.uppercase()
    val content = File(profiles, "$xuid/content/$title")
    val shared = File(profiles, "${SaveTransfer.NO_PROFILE_XUID}/content/$title")
    val settings = File(profiles, "$xuid/settings/$title.bin")
    private val achievements = File(profiles, "$xuid/achievements/$title")

    @OptIn(ExperimentalPathApi::class)
    fun clear() {
        require(validTitle(title) && xuid.matches(Regex("[0-9A-F]{16}")))
        val saves = setOf(content, shared)
        // Reject redirected parents before deleting anything. Path deletion skips nested links.
        val root = profiles.canonicalFile
        for (target in saves + settings + achievements) {
            if (target.canonicalFile != root.resolve(target.relativeTo(profiles))) {
                throw IOException("Unexpected game data path")
            }
        }
        for (directory in saves) directory.toPath().deleteRecursively()
        Files.deleteIfExists(settings.toPath())
        Files.deleteIfExists(achievements.toPath())
    }

    companion object {
        fun validTitle(id: String) = id != "00000000" && id.matches(Regex("[0-9a-fA-F]{8}"))
    }
}
