// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import android.content.Context
import android.net.Uri
import android.util.AtomicFile
import dev.frey.emu.R
import dev.frey.emu.core.NativeCore
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.CancellationException

/** Keep scan results translatable across activity recreation without retaining the activity. */
class ScanMessage(@androidx.annotation.StringRes private val resource: Int, private vararg val args: Any) {
    fun text(context: Context): String = context.getString(resource, *args)
}

class ScanFailure(val reason: ScanMessage) : Exception()

/**
 * The game library: the chosen directory, the cached index, and the scan that rebuilds it.
 *
 * A scan is transactional: cancellation or a lost directory grant leaves the previous index.
 * One unreadable dump becomes a warning, never the end of the scan.
 */
class LibraryRepository(private val context: Context) {

    data class ScanResult(val games: List<Game>, val warnings: List<ScanMessage>)

    companion object {
        private const val PREFERENCES = "library"
        private const val KEY_ROOT = "root"
        private const val INDEX_VERSION = 1
        private const val MAX_ICON_SIDE = 4096
    }

    private val directory = File(context.filesDir, "library").apply { mkdirs() }
    private val icons = File(directory, "icons").apply { mkdirs() }
    private val index = AtomicFile(File(directory, "index.json"))
    private val covers = CoverStore(File(directory, "covers"))
    private val preferences = context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)

    /** SAF tree URI of the games directory, empty until chosen */
    var root: String
        get() = preferences.getString(KEY_ROOT, "") ?: ""
        set(value) {
            preferences.edit().putString(KEY_ROOT, value).apply()
        }

    fun load(): List<Game> = runCatching {
        val json = JSONObject(index.openRead().bufferedReader().use { it.readText() })
        if (json.optInt("version") != INDEX_VERSION || json.optString("root") != root) return emptyList()
        val rows = json.getJSONArray("games")
        (0 until rows.length()).map { gameFromJson(rows.getJSONObject(it)) }
    }.getOrDefault(emptyList())

    fun scan(cancelled: () -> Boolean, progress: (ScanMessage) -> Unit): ScanResult {
        val selected = root
        check(selected.isNotBlank()) { "No games directory selected" }
        val tree = Uri.parse(selected)
        val warnings = mutableListOf<ScanMessage>()
        val candidates = GameScanner(context.contentResolver).scan(tree, cancelled) { progress(ScanMessage(R.string.detail_folder, it)) }

        val games = mutableListOf<Game>()
        // DLC packages by the title id of their game
        val dlc = mutableMapOf<String, MutableList<DlcPackage>>()
        for (candidate in candidates) {
            if (cancelled()) throw CancellationException()
            progress(ScanMessage(R.string.detail_reading, candidate.fallbackName))
            try {
                when (val found = read(candidate)) {
                    is Found.AGame -> games += found.game
                    is Found.ADlc -> dlc.getOrPut(found.titleId) { mutableListOf() } += found.dlc
                    null -> Unit
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                android.util.Log.w("frey", "Game metadata unavailable", e)
                warnings += ScanMessage(R.string.detail_bad_game, candidate.fallbackName)
            }
        }

        val gameTitles = games.map { it.titleId }.toSet()
        for ((titleId, packages) in dlc) {
            if (titleId !in gameTitles) {
                warnings += ScanMessage(R.string.detail_missing_game, titleId, packages.joinToString { it.name })
            }
        }
        val withCovers = games.map { it.copy(dlc = dlc[it.titleId].orEmpty().sortedBy { p -> p.name.lowercase(Locale.ROOT) }) }
            .distinctBy { it.uri }
            .sortedWith(compareBy<Game> { it.title.lowercase(Locale.ROOT) }.thenBy { it.disc })
            .map { game ->
            if (cancelled()) throw CancellationException()
            progress(ScanMessage(R.string.detail_loading_cover, game.title))
            val cover = covers.cover(game.titleId, cancelled) {
                android.util.Log.w("frey", it)
                warnings += ScanMessage(R.string.detail_missing_cover, game.title)
            }
            if (cover != null) game.copy(cover = cover.absolutePath) else game
        }
        check(root == selected) { "The games directory changed during the scan" }
        save(withCovers, selected)
        return ScanResult(withCovers, warnings)
    }

    /** What a candidate turned out to be */
    private sealed interface Found {
        data class AGame(val game: Game) : Found
        data class ADlc(val titleId: String, val dlc: DlcPackage) : Found
    }

    private fun read(candidate: GameScanner.Candidate): Found? {
        val descriptor = context.contentResolver.openFileDescriptor(candidate.document, "r")
            ?: error("cannot open")
        val bytes = NativeCore.readMetadata(descriptor.detachFd(), candidate.kind)
            ?: error("the core returned nothing")
        return when (val record = MetadataRecord.parse(bytes)) {
            is MetadataRecord.NotAGame -> null
            is MetadataRecord.Failed -> error(record.message)
            is MetadataRecord.Dlc -> Found.ADlc(
                "%08X".format(record.titleId),
                DlcPackage(candidate.document.toString(), record.name.ifBlank { candidate.fallbackName }),
            )
            is MetadataRecord.Found -> {
                val uri = candidate.document.toString()
                val nameFromFile = record.title.isBlank()
                Found.AGame(Game(
                    uri = uri,
                    title = if (nameFromFile) candidate.fallbackName else record.title,
                    format = record.format,
                    titleId = "%08X".format(record.titleId),
                    mediaId = "%08X".format(record.mediaId),
                    disc = record.disc,
                    discs = record.discs,
                    nameSource = if (nameFromFile) NameSource.FileName else record.nameSource,
                    icon = saveIcon(uri, record.icon),
                    note = record.note,
                ))
            }
        }
    }

    /** Stores the embedded PNG under a name derived from the document; empty when unusable. */
    private fun saveIcon(uri: String, png: ByteArray): String {
        if (png.isEmpty()) return ""
        val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeByteArray(png, 0, png.size, bounds)
        if (bounds.outWidth !in 1..MAX_ICON_SIDE || bounds.outHeight !in 1..MAX_ICON_SIDE) return ""
        val name = MessageDigest.getInstance("SHA-256")
            .digest(uri.toByteArray())
            .joinToString("") { "%02x".format(it) }
        val target = AtomicFile(File(icons, "$name.png"))
        val output = target.startWrite()
        try {
            output.write(png)
            target.finishWrite(output)
        } catch (e: Exception) {
            target.failWrite(output)
            throw e
        }
        return target.baseFile.absolutePath
    }

    private fun save(games: List<Game>, selected: String) {
        val rows = JSONArray()
        games.forEach { rows.put(gameToJson(it)) }
        val json = JSONObject()
            .put("version", INDEX_VERSION)
            .put("root", selected)
            .put("games", rows)
        val output = index.startWrite()
        try {
            output.write(json.toString().toByteArray())
            index.finishWrite(output)
        } catch (e: Exception) {
            index.failWrite(output)
            throw e
        }
    }

    private fun gameToJson(game: Game) = JSONObject()
        .put("uri", game.uri)
        .put("title", game.title)
        .put("format", game.format)
        .put("titleId", game.titleId)
        .put("mediaId", game.mediaId)
        .put("disc", game.disc)
        .put("discs", game.discs)
        .put("nameSource", game.nameSource.name)
        .put("icon", game.icon)
        .put("cover", game.cover)
        .put("note", game.note)
        .put("dlc", JSONArray().apply { game.dlc.forEach { put(JSONObject().put("uri", it.uri).put("name", it.name)) } })

    private fun gameFromJson(json: JSONObject) = Game(
        uri = json.getString("uri"),
        title = json.getString("title"),
        format = json.getString("format"),
        titleId = json.optString("titleId"),
        mediaId = json.optString("mediaId"),
        disc = json.optInt("disc"),
        discs = json.optInt("discs"),
        nameSource = runCatching { NameSource.valueOf(json.optString("nameSource")) }
            .getOrDefault(NameSource.FileName),
        icon = json.optString("icon"),
        cover = json.optString("cover"),
        note = json.optString("note"),
        dlc = json.optJSONArray("dlc")?.let { rows ->
            (0 until rows.length()).map { rows.getJSONObject(it).let { row -> DlcPackage(row.getString("uri"), row.getString("name")) } }
        }.orEmpty(),
    )
}
