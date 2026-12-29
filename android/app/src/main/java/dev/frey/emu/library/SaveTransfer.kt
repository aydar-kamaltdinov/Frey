// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.StandardOpenOption.CREATE_NEW
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.CRC32
import java.util.zip.CheckedInputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

/**
 * One game's saves moved between devices as a zip: the signed-in profile's saves and settings
 * of that game, the saves made with nobody signed in, and a manifest naming the game and the
 * profile. The profile directory's layout is the core's (`kernel/user_storage.rs`):
 *
 * ```text
 * <profiles>/<XUID>/content/<TitleID>/<type>/<name>/...   saves of the profile
 * <profiles>/<XUID>/settings/<TitleID>.bin                its settings the game wrote
 * <profiles>/0000000000000000/content/<TitleID>/...       saves made with nobody signed in
 * ```
 *
 * In the zip they are `profile/content/...`, `profile/settings/<TitleID>.bin` and
 * `shared/content/...`. Titles may keep the owner's XUID inside their saves, so the manifest
 * keeps it: an import into a profile with another XUID is said first (`SaveImport`).
 */
object SaveTransfer {
    const val MANIFEST = "frey-saves.json"
    private const val MANIFEST_FORMAT = 1
    private const val PROFILE_PREFIX = "profile/"
    private const val SHARED_PREFIX = "shared/"
    private const val CONTENT = "content"
    private const val SETTINGS = "settings"
    /** The XUID directory of saves made with nobody signed in */
    const val NO_PROFILE_XUID = "0000000000000000"
    private const val BACKUPS = "save-backups"
    private const val BUFFER_SIZE = 64 * 1024
    private const val MANIFEST_LIMIT = 64 * 1024
    private val titlePattern = Regex("[0-9A-F]{8}")
    private val xuidPattern = Regex("[0-9A-F]{16}")

    data class Manifest(val titleId: String, val xuid: String, val gamertag: String, val appVersion: String)

    /** Whether the game has saves (or settings) to export for profile [xuid] */
    fun hasSaves(profiles: File, xuid: String, titleId: String): Boolean {
        val places = GameData(profiles, xuid, titleId)
        return hasFiles(places.content) || places.settings.isFile || hasFiles(places.shared)
    }

    /** Writes the game's saves of profile [xuid] as a zip to [out]; the number of files written */
    fun export(profiles: File, xuid: String, gamertag: String, titleId: String, appVersion: String, out: OutputStream): Int {
        val title = titleId.uppercase(Locale.ROOT)
        val places = GameData(profiles, xuid, title)
        var files = 0
        ZipOutputStream(out).use { zip ->
            val manifest = JSONObject()
                .put("format", MANIFEST_FORMAT)
                .put("titleId", title)
                .put("xuid", xuid)
                .put("gamertag", gamertag)
                .put("appVersion", appVersion)
            zip.putNextEntry(ZipEntry(MANIFEST))
            zip.write(manifest.toString(2).toByteArray())
            zip.closeEntry()
            files += addTree(zip, places.content, "$PROFILE_PREFIX$CONTENT/$title")
            if (places.settings.isFile) {
                files += addFile(zip, places.settings, "$PROFILE_PREFIX$SETTINGS/$title.bin")
            }
            // Without a profile its saves are the shared ones: not twice
            if (xuid != NO_PROFILE_XUID) files += addTree(zip, places.shared, "$SHARED_PREFIX$CONTENT/$title")
        }
        return files
    }

    /** The manifest of a save zip; null when the zip has none or it cannot be read */
    fun readManifest(input: InputStream): Manifest? = runCatching {
        ZipInputStream(input).use { zip ->
            generateSequence { zip.nextEntry }.firstOrNull { it.name == MANIFEST } ?: return@use null
            parseManifest(zip)
        }
    }.getOrNull()

    private fun parseManifest(input: InputStream): Manifest {
        val bytes = ByteArray(MANIFEST_LIMIT + 1)
        var size = 0
        while (size <= MANIFEST_LIMIT) {
            val count = input.read(bytes, size, bytes.size - size)
            if (count == -1) break
            size += count
        }
        require(size <= MANIFEST_LIMIT)
        val json = JSONObject(String(bytes, 0, size, Charsets.UTF_8))
        require(json.optInt("format") == MANIFEST_FORMAT)
        val title = json.getString("titleId").uppercase(Locale.ROOT)
        val owner = json.getString("xuid").uppercase(Locale.ROOT)
        require(title.matches(titlePattern) && owner.matches(xuidPattern))
        return Manifest(title, owner, json.optString("gamertag"), json.optString("appVersion"))
    }

    /**
     * Snapshot the source once. ZipFile requires the central directory, so a truncated
     * document ending between entries cannot be mistaken for a complete set of saves.
     * Only packages present in the archive and its optional settings file are replaced.
     */
    @Synchronized
    fun import(
        profiles: File,
        xuid: String,
        gamertag: String,
        titleId: String,
        appVersion: String,
        expected: Manifest? = null,
        open: () -> InputStream,
    ): Int {
        val title = titleId.uppercase(Locale.ROOT)
        require(title.matches(titlePattern) && xuid.matches(xuidPattern))
        return StagedSaves(profiles).use { staged ->
            open().use { Files.copy(it, staged.archive.toPath()) }
            val files = extract(staged, xuid, title, expected)
            backUp(profiles, xuid, gamertag, title, appVersion)
            staged.publish()
            files
        }
    }

    class UnexpectedFile(val entry: String) : IllegalArgumentException("Unexpected file: $entry")
    class EmptyArchive : IllegalArgumentException("No saves in the archive")

    private fun extract(staged: StagedSaves, xuid: String, title: String, expected: Manifest?): Int {
        val places = GameData(staged.incoming, xuid, title)
        var foundManifest = false
        var files = 0
        ZipFile(staged.archive).use { zip ->
            for (entry in zip.entries()) {
                if (entry.isDirectory) continue
                CheckedInputStream(zip.getInputStream(entry), CRC32()).use { stream ->
                    if (entry.name == MANIFEST) {
                        require(!foundManifest)
                        val manifest = parseManifest(stream)
                        require(manifest.titleId == title && (expected == null || manifest == expected))
                        foundManifest = true
                    } else {
                        val (target, replacement) = destination(places, title, entry.name)
                        Files.createDirectories(target.toPath().parent)
                        val count = Files.newOutputStream(target.toPath(), CREATE_NEW).use { stream.copyTo(it, BUFFER_SIZE) }
                        require(count == entry.size)
                        staged.include(replacement)
                        files++
                    }
                    require(stream.checksum.value == entry.crc)
                }
            }
        }
        require(foundManifest)
        if (files == 0) throw EmptyArchive()
        return files
    }

    /** A file in the staging tree and the whole unit replaced by its import. */
    private fun destination(places: GameData, title: String, name: String): Pair<File, File> {
        if (name == "$PROFILE_PREFIX$SETTINGS/$title.bin") return places.settings to places.settings
        val root = when {
            name.startsWith("$PROFILE_PREFIX$CONTENT/$title/") -> places.content
            name.startsWith("$SHARED_PREFIX$CONTENT/$title/") -> places.shared
            else -> throw UnexpectedFile(name)
        }
        // <prefix>/content/<title>/<type>/<package>/<file...>
        val parts = name.split('/')
        if (parts.size < 6 || parts.any { it.isEmpty() || it == "." || it == ".." || it.contains('\\') }) {
            throw UnexpectedFile(name)
        }
        val directory = root.resolve("${parts[3]}/${parts[4]}")
        return directory.resolve(parts.drop(5).joinToString("/")) to directory
    }

    /** Keeps the game's present saves of profile [xuid] in `save-backups` (when there are any) */
    private fun backUp(profiles: File, xuid: String, gamertag: String, title: String, appVersion: String) {
        if (!hasSaves(profiles, xuid, title)) return
        val directory = File(profiles.parentFile, BACKUPS).apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(Date())
        val partial = Files.createTempFile(directory.toPath(), "$title-$xuid-$stamp-", ".partial")
        try {
            Files.newOutputStream(partial).use { export(profiles, xuid, gamertag, title, appVersion, it) }
            Files.move(partial, partial.resolveSibling(partial.toFile().nameWithoutExtension + ".zip"))
        } finally {
            Files.deleteIfExists(partial)
        }
    }

    private fun saveFiles(directory: File) = directory.walkTopDown()
        .onEnter { !Files.isSymbolicLink(it.toPath()) }
        .onFail { _, error -> throw error }
        .filter { it.isFile && !Files.isSymbolicLink(it.toPath()) }

    private fun hasFiles(directory: File): Boolean = saveFiles(directory).any()

    private fun addTree(zip: ZipOutputStream, root: File, prefix: String): Int {
        if (!root.isDirectory) return 0
        var files = 0
        for (file in saveFiles(root).sortedBy { it.path }) {
            files += addFile(zip, file, "$prefix/${file.relativeTo(root).invariantSeparatorsPath}")
        }
        return files
    }

    private fun addFile(zip: ZipOutputStream, file: File, name: String): Int {
        zip.putNextEntry(ZipEntry(name))
        file.inputStream().use { it.copyTo(zip, BUFFER_SIZE) }
        zip.closeEntry()
        return 1
    }
}
