// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.zip.ZipEntry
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

    data class Manifest(val titleId: String, val xuid: String, val gamertag: String, val appVersion: String)

    /** The game's save places of profile [xuid]: content directory and settings file */
    private class Places(profiles: File, xuid: String, titleId: String) {
        val content = File(profiles, "$xuid/$CONTENT/$titleId")
        val settings = File(profiles, "$xuid/$SETTINGS/$titleId.bin")
        val shared = File(profiles, "$NO_PROFILE_XUID/$CONTENT/$titleId")
    }

    /** Whether the game has saves (or settings) to export for profile [xuid] */
    fun hasSaves(profiles: File, xuid: String, titleId: String): Boolean {
        val places = Places(profiles, xuid, titleId.uppercase(Locale.ROOT))
        return hasFiles(places.content) || places.settings.isFile || hasFiles(places.shared)
    }

    /** Writes the game's saves of profile [xuid] as a zip to [out]; the number of files written */
    fun export(profiles: File, xuid: String, gamertag: String, titleId: String, appVersion: String, out: OutputStream): Int {
        val title = titleId.uppercase(Locale.ROOT)
        val places = Places(profiles, xuid, title)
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
            val json = JSONObject(zip.readBytes().toString(Charsets.UTF_8))
            if (json.optInt("format") != MANIFEST_FORMAT) return@use null
            Manifest(
                titleId = json.getString("titleId").uppercase(Locale.ROOT),
                xuid = json.getString("xuid").uppercase(Locale.ROOT),
                gamertag = json.optString("gamertag"),
                appVersion = json.optString("appVersion"),
            )
        }
    }.getOrNull()

    /**
     * Puts the saves of a zip for game [titleId] into profile [xuid]: each save package in the zip
     * replaces the one of the same name, the settings file is replaced when the zip has one, other
     * saves stay. The game's saves as they were are kept first in `save-backups` next to the
     * profiles (a zip of the same kind). [open] is called twice: the zip is checked whole before
     * anything is written. The number of files written.
     */
    fun import(profiles: File, xuid: String, gamertag: String, titleId: String, appVersion: String, open: () -> InputStream): Int {
        val title = titleId.uppercase(Locale.ROOT)
        val entries = open().use { checkedEntries(it, title) }
        val places = Places(profiles, xuid, title)
        backUp(profiles, xuid, gamertag, title, appVersion)
        // The packages the zip brings replace whole ones: a file the new save lacks must not stay
        for (target in entries.map { packageDirectory(places, it) }.distinct()) target?.deleteRecursively()
        var files = 0
        open().use { input ->
            ZipInputStream(input).use { zip ->
                for (entry in generateSequence { zip.nextEntry }) {
                    if (entry.isDirectory || entry.name == MANIFEST) continue
                    val target = targetFile(places, entry.name) ?: continue
                    target.parentFile?.mkdirs()
                    target.outputStream().use { zip.copyTo(it, BUFFER_SIZE) }
                    files++
                }
            }
        }
        return files
    }

    class UnexpectedFile(val entry: String) : IllegalArgumentException("Unexpected file: $entry")
    class EmptyArchive : IllegalArgumentException("No saves in the archive")

    /** The entries of a save zip for [title], all checked: only the game's save places, no way out */
    private fun checkedEntries(input: InputStream, title: String): List<String> {
        val names = mutableListOf<String>()
        ZipInputStream(input).use { zip ->
            for (entry in generateSequence { zip.nextEntry }) {
                if (entry.isDirectory || entry.name == MANIFEST) continue
                if (!isSavePath(entry.name, title)) throw UnexpectedFile(entry.name)
                names += entry.name
            }
        }
        if (names.isEmpty()) throw EmptyArchive()
        return names
    }

    private fun isSavePath(name: String, title: String): Boolean {
        val parts = name.split('/')
        if (parts.any { it.isEmpty() || it == "." || it == ".." || it.contains('\\') }) return false
        return when {
            name == "$PROFILE_PREFIX$SETTINGS/$title.bin" -> true
            name.startsWith("$PROFILE_PREFIX$CONTENT/$title/") || name.startsWith("$SHARED_PREFIX$CONTENT/$title/") ->
                // <prefix>/content/<title>/<type>/<name>/<file...>
                parts.size >= 6
            else -> false
        }
    }

    /** Where a checked entry goes in the profile directory */
    private fun targetFile(places: Places, name: String): File? {
        val parts = name.split('/')
        return when {
            name.endsWith("/$SETTINGS/${places.settings.name}") && name.startsWith(PROFILE_PREFIX) -> places.settings
            name.startsWith(PROFILE_PREFIX) -> File(places.content, parts.drop(3).joinToString("/"))
            name.startsWith(SHARED_PREFIX) -> File(places.shared, parts.drop(3).joinToString("/"))
            else -> null
        }
    }

    /** The save package directory a content entry belongs to (`<type>/<name>`); null for settings */
    private fun packageDirectory(places: Places, name: String): File? {
        val parts = name.split('/')
        if (parts.size < 6) return null
        val root = if (name.startsWith(PROFILE_PREFIX)) places.content else places.shared
        return File(root, "${parts[3]}/${parts[4]}")
    }

    /** Keeps the game's present saves of profile [xuid] in `save-backups` (when there are any) */
    private fun backUp(profiles: File, xuid: String, gamertag: String, title: String, appVersion: String) {
        if (!hasSaves(profiles, xuid, title)) return
        val directory = File(profiles.parentFile, BACKUPS).apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.ROOT).format(Date())
        File(directory, "$title-$xuid-$stamp.zip").outputStream().use { export(profiles, xuid, gamertag, title, appVersion, it) }
    }

    private fun hasFiles(directory: File): Boolean = directory.walkTopDown().any { it.isFile }

    private fun addTree(zip: ZipOutputStream, root: File, prefix: String): Int {
        if (!root.isDirectory) return 0
        var files = 0
        for (file in root.walkTopDown().filter { it.isFile }.sortedBy { it.path }) {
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
