// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import kotlin.io.path.ExperimentalPathApi
import kotlin.io.path.deleteRecursively

/**
 * One private workspace on the profile volume. Incoming packages and previous versions
 * mirror the profile tree so each replacement is a rename. The ZIP backup is made before
 * the first rename and remains available even after a process exit.
 */
internal class StagedSaves(private val profiles: File) : Closeable {
    private val workspace = Files.createTempDirectory(Files.createDirectories(profiles.toPath()), ".import-").toFile()
    val archive = workspace.resolve("source.zip")
    val incoming = workspace.resolve("new")
    private val previous = workspace.resolve("previous")
    private val replacements = linkedSetOf<File>()
    private var keepRecovery = false

    /** [source] is the staged package directory or settings file. Never follow a redirected parent. */
    fun include(source: File) {
        val relative = source.relativeTo(incoming)
        if (!replacements.add(relative)) return
        val target = profiles.resolve(relative)
        if (target.exists() && (target.isDirectory != source.isDirectory || target.isFile != source.isFile)) {
            throw IOException("Unexpected save type")
        }
        if (target.canonicalFile != profiles.canonicalFile.resolve(relative) || Files.isSymbolicLink(target.toPath())) {
            throw IOException("Unexpected save path")
        }
    }

    fun publish() {
        val undo = ArrayDeque<Pair<File, File>>()
        try {
            for (relative in replacements) {
                val target = profiles.resolve(relative)
                if (Files.exists(target.toPath(), NOFOLLOW_LINKS)) {
                    val old = previous.resolve(relative)
                    move(target, old)
                    undo.addFirst(old to target)
                }
                val source = incoming.resolve(relative)
                move(source, target)
                undo.addFirst(target to source)
            }
        } catch (failure: Exception) {
            // Undo every completed move in reverse order. If the filesystem itself failed,
            // leave the previous versions on disk alongside the permanent ZIP backup.
            for ((from, to) in undo) {
                try {
                    move(from, to)
                } catch (error: Exception) {
                    keepRecovery = true
                    failure.addSuppressed(error)
                }
            }
            throw failure
        }
    }

    private fun move(from: File, to: File) {
        Files.createDirectories(to.toPath().parent)
        Files.move(from.toPath(), to.toPath())
    }

    @OptIn(ExperimentalPathApi::class)
    override fun close() {
        // Cleanup failure does not undo an already published import.
        if (!keepRecovery) runCatching { workspace.toPath().deleteRecursively() }
    }
}
