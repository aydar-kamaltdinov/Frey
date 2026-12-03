// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.games

import android.content.Context
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import dev.frey.emu.BuildConfig
import dev.frey.emu.library.Game
import dev.frey.emu.library.SaveTransfer
import dev.frey.emu.settings.GameLanguages
import dev.frey.emu.settings.Profiles
import dev.frey.emu.core.NativeCore
import dev.frey.emu.run.dumpPath
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.rememberCoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import dev.frey.emu.library.NameSource

@Composable
fun GameDetailsDialog(game: Game, onLaunch: () -> Unit, onDismiss: () -> Unit) {
    val context = LocalContext.current
    var message by remember { mutableStateOf<String?>(null) }
    // A zip whose saves come from another profile: asked before importing
    var foreign by remember { mutableStateOf<Pair<Uri, SaveTransfer.Manifest>?>(null) }
    // The language chosen for the game, and the game's languages while the list is open
    var language by remember { mutableStateOf(GameLanguages.chosen(context, game.titleId)) }
    var languages by remember { mutableStateOf<List<Int>?>(null) }
    val scope = rememberCoroutineScope()
    val exporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument(ZIP_TYPE)) { uri ->
        uri ?: return@rememberLauncherForActivityResult
        message = exportSaves(context, game, uri)
    }
    val importer = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri ?: return@rememberLauncherForActivityResult
        val manifest = context.contentResolver.openInputStream(uri)?.use { SaveTransfer.readManifest(it) }
        val current = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
        message = when {
            manifest == null -> "This file is not a Frey save archive."
            manifest.titleId != game.titleId.uppercase(Locale.ROOT) ->
                "These saves are for another game (${manifest.titleId})."
            manifest.xuid != current && manifest.xuid != SaveTransfer.NO_PROFILE_XUID -> {
                foreign = uri to manifest
                null
            }
            else -> importSaves(context, game, uri)
        }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(game.title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${game.format} · ${game.titleId}")
                if (game.discs > 1) Text("Disc ${game.disc} / ${game.discs}")
                Text("Title from: ${nameSource(game.nameSource)}", style = MaterialTheme.typography.bodySmall)
                Text("Image: ${imageSource(game)}", style = MaterialTheme.typography.bodySmall)
                if (game.note.isNotBlank()) {
                    Text("Metadata read in part: ${game.note}", style = MaterialTheme.typography.bodySmall)
                }
                if (game.dlc.isEmpty()) {
                    Text("DLC: none found in the games folder", style = MaterialTheme.typography.bodySmall)
                } else {
                    Text("DLC (${game.dlc.size}):", style = MaterialTheme.typography.bodySmall)
                    game.dlc.forEach { Text("• ${it.name}", style = MaterialTheme.typography.bodySmall) }
                }
                TextButton(onClick = {
                    scope.launch {
                        val found = withContext(Dispatchers.IO) { readLanguages(game) }
                        found.onSuccess { languages = it }.onFailure { message = "Languages not read: ${it.message}" }
                    }
                }) {
                    Text("Game language: ${if (language == GameLanguages.DEFAULT) "default (English)" else GameLanguages.name(language)}")
                }
                Text("The emulator is in development: games may not work.")
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    TextButton(onClick = {
                        val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
                        if (SaveTransfer.hasSaves(Profiles.directory(context), xuid, game.titleId)) {
                            exporter.launch(archiveName(game))
                        } else {
                            message = "This game has no saves yet."
                        }
                    }) { Text("Export saves") }
                    TextButton(onClick = { importer.launch(arrayOf(ZIP_TYPE, "application/octet-stream")) }) {
                        Text("Import saves")
                    }
                }
                message?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = { TextButton(onClick = onLaunch) { Text("Launch") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Close") } },
    )
    languages?.let { available ->
        LanguageDialog(
            available = available,
            chosen = language,
            onChoose = { id ->
                GameLanguages.choose(context, game.titleId, id)
                language = id
                languages = null
            },
            onCancel = { languages = null },
        )
    }
    foreign?.let { (uri, manifest) ->
        ForeignSavesDialog(
            context = context,
            manifest = manifest,
            onImportHere = { foreign = null; message = importSaves(context, game, uri) },
            onSwitchProfile = {
                foreign = null
                message = if (Profiles.signIn(context, manifest.xuid, manifest.gamertag)) {
                    importSaves(context, game, uri)
                } else {
                    "Could not switch to the profile \"${manifest.gamertag}\"."
                }
            },
            onCancel = { foreign = null },
        )
    }
}

/**
 * Saves made by another profile (its XUID differs): games may keep the owner inside their saves
 * and refuse them in another profile. Import into the current profile anyway, or switch to the
 * saves' profile (its XUID, so the saves are its own; the current profile's saves stay on disk).
 */
@Composable
private fun ForeignSavesDialog(
    context: Context,
    manifest: SaveTransfer.Manifest,
    onImportHere: () -> Unit,
    onSwitchProfile: () -> Unit,
    onCancel: () -> Unit,
) {
    val current = Profiles.name(context)
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text("Saves of another profile") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("These saves were made by the profile \"${manifest.gamertag}\". Some games do not accept saves of another profile.")
                TextButton(onClick = onSwitchProfile) { Text("Switch to \"${manifest.gamertag}\" and import") }
                TextButton(onClick = onImportHere) {
                    Text(if (current != null) "Import into \"$current\"" else "Import without a profile")
                }
            }
        },
        confirmButton = {},
        dismissButton = { TextButton(onClick = onCancel) { Text("Cancel") } },
    )
}

/**
 * The languages the game has (its string tables, read by the core from its executable); the
 * game reads the dump by path, which needs the all-files access grant.
 */
private fun readLanguages(game: Game): Result<List<Int>> = runCatching {
    check(android.os.Environment.isExternalStorageManager()) { "access to all files is needed (granted when a game is launched)" }
    val path = dumpPath(game.uri) ?: error("the game's path was not found")
    NativeCore.gameLanguages(path).toList()
}

/** The game's languages to choose from, the default first; the chosen one is marked */
@Composable
private fun LanguageDialog(available: List<Int>, chosen: Int, onChoose: (Int) -> Unit, onCancel: () -> Unit) {
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text("Game language") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                val options = listOf(GameLanguages.DEFAULT) + available
                options.forEach { id ->
                    val name = if (id == GameLanguages.DEFAULT) "Default (English)" else GameLanguages.name(id)
                    TextButton(onClick = { onChoose(id) }) { Text(if (id == chosen) "✓ $name" else name) }
                }
                if (available.isEmpty()) Text("The game lists no languages.", style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = {},
        dismissButton = { TextButton(onClick = onCancel) { Text("Cancel") } },
    )
}

private const val ZIP_TYPE = "application/zip"

/** The suggested file name: the game's title without characters file systems refuse */
private fun archiveName(game: Game): String =
    "${game.title.replace(Regex("[\\\\/:*?\"<>|]"), " ").trim()} saves.zip"

private fun exportSaves(context: Context, game: Game, uri: Uri): String = runCatching {
    val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
    val files = context.contentResolver.openOutputStream(uri)?.use {
        SaveTransfer.export(Profiles.directory(context), xuid, Profiles.name(context).orEmpty(), game.titleId, BuildConfig.GIT_TAG, it)
    } ?: error("the file could not be opened")
    "Exported $files files."
}.getOrElse { "Export failed: ${it.message}" }

private fun importSaves(context: Context, game: Game, uri: Uri): String = runCatching {
    val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
    val files = SaveTransfer.import(Profiles.directory(context), xuid, Profiles.name(context).orEmpty(), game.titleId, BuildConfig.GIT_TAG) {
        context.contentResolver.openInputStream(uri) ?: error("the file could not be opened")
    }
    "Imported $files files. The previous saves are kept in save-backups."
}.getOrElse { "Import failed: ${it.message}" }

private fun nameSource(source: NameSource) = when (source) {
    NameSource.PackageHeader -> "package header"
    NameSource.TitleResource -> "game resources (XDBF)"
    NameSource.FileName -> "file or folder name"
}

private fun imageSource(game: Game) = when {
    game.cover.isNotBlank() -> "XboxUnity cover"
    game.icon.isNotBlank() -> "built-in icon"
    else -> "none"
}
