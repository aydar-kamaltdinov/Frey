// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.games

import android.content.Context
import android.os.Build
import android.os.Environment
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import dev.frey.emu.R
import dev.frey.emu.BuildConfig
import dev.frey.emu.library.Game
import dev.frey.emu.library.GameData
import dev.frey.emu.library.SaveTransfer
import dev.frey.emu.settings.AppLanguage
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
    var confirmClear by remember(game) { mutableStateOf(false) }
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
        val manifest = runCatching {
            context.contentResolver.openInputStream(uri)?.use { SaveTransfer.readManifest(it) }
        }.getOrElse {
            message = context.getString(R.string.detail_open)
            return@rememberLauncherForActivityResult
        }
        val current = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
        message = when {
            manifest == null -> context.getString(R.string.detail_archive)
            manifest.titleId != game.titleId.uppercase(Locale.ROOT) ->
                context.getString(R.string.detail_wrong_game, manifest.titleId)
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
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${game.format} · ${game.titleId}")
                if (game.discs > 1) Text(stringResource(R.string.detail_disc, game.disc, game.discs))
                Text(stringResource(R.string.detail_title_source, nameSource(game.nameSource)), style = MaterialTheme.typography.bodySmall)
                Text(stringResource(R.string.detail_image, imageSource(game)), style = MaterialTheme.typography.bodySmall)
                if (game.note.isNotBlank()) {
                    Text(stringResource(R.string.detail_metadata, game.note), style = MaterialTheme.typography.bodySmall)
                }
                if (game.dlc.isEmpty()) {
                    Text(stringResource(R.string.detail_no_dlc), style = MaterialTheme.typography.bodySmall)
                } else {
                    Text(stringResource(R.string.detail_dlc, game.dlc.size), style = MaterialTheme.typography.bodySmall)
                    game.dlc.forEach { Text("• ${it.name}", style = MaterialTheme.typography.bodySmall) }
                }
                TextButton(onClick = {
                    scope.launch {
                        val found = withContext(Dispatchers.IO) { readLanguages(context, game) }
                        found.onSuccess { languages = it }.onFailure {
                            message = if (it is IllegalStateException) it.message else context.getString(R.string.detail_read_error)
                        }
                    }
                }) {
                    Text(stringResource(R.string.detail_language, languageName(language)))
                }
                Text(stringResource(R.string.detail_warning))
                Column {
                    TextButton(onClick = {
                        val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
                        if (SaveTransfer.hasSaves(Profiles.directory(context), xuid, game.titleId)) {
                            exporter.launch(archiveName(context, game))
                        } else {
                            message = context.getString(R.string.detail_empty)
                        }
                    }) { Text(stringResource(R.string.detail_export)) }
                    TextButton(onClick = { importer.launch(arrayOf(ZIP_TYPE, "application/octet-stream")) }) {
                        Text(stringResource(R.string.detail_import))
                    }
                    if (GameData.validTitle(game.titleId)) {
                        TextButton(onClick = { confirmClear = true }) {
                            Text(stringResource(R.string.detail_clear), color = MaterialTheme.colorScheme.error)
                        }
                    }
                }
                message?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = { TextButton(onClick = onLaunch) { Text(stringResource(R.string.detail_launch)) } },
        dismissButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.close)) } },
    )
    if (confirmClear) {
        ClearGameDataDialog(game, onCancel = { confirmClear = false }) { result ->
            confirmClear = false
            message = context.getString(result)
        }
    }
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
                    context.getString(R.string.detail_switch_failed, manifest.gamertag)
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
        title = { Text(stringResource(R.string.detail_foreign)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(stringResource(R.string.detail_foreign_info, manifest.gamertag))
                TextButton(onClick = onSwitchProfile) { Text(stringResource(R.string.detail_switch, manifest.gamertag)) }
                TextButton(onClick = onImportHere) {
                    Text(if (current != null) stringResource(R.string.detail_into, current) else stringResource(R.string.detail_no_profile))
                }
            }
        },
        confirmButton = {},
        dismissButton = { TextButton(onClick = onCancel) { Text(stringResource(R.string.detail_cancel)) } },
    )
}

/**
 * The languages the game has (its string tables, read by the core from its executable); the
 * game reads the dump by path, which needs the all-files access grant.
 */
private fun readLanguages(context: Context, game: Game): Result<List<Int>> = runCatching {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        check(Environment.isExternalStorageManager()) { context.getString(R.string.detail_grant) }
    }
    val path = dumpPath(game.uri) ?: error(context.getString(R.string.detail_path))
    NativeCore.gameLanguages(path).toList()
}

@Composable
private fun languageName(id: Int): String =
    if (id == GameLanguages.DEFAULT) {
        stringResource(R.string.detail_default, GameLanguages.name(AppLanguage.current.gameId))
    } else {
        GameLanguages.name(id)
    }

/** The game's languages to choose from, the default first; the chosen one is marked */
@Composable
private fun LanguageDialog(available: List<Int>, chosen: Int, onChoose: (Int) -> Unit, onCancel: () -> Unit) {
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text(stringResource(R.string.detail_select)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                val options = listOf(GameLanguages.DEFAULT) + available
                options.forEach { id ->
                    val name = languageName(id)
                    TextButton(onClick = { onChoose(id) }) { Text(if (id == chosen) "✓ $name" else name) }
                }
                if (available.isEmpty()) Text(stringResource(R.string.detail_no_languages), style = MaterialTheme.typography.bodySmall)
            }
        },
        confirmButton = {},
        dismissButton = { TextButton(onClick = onCancel) { Text(stringResource(R.string.detail_cancel)) } },
    )
}

private const val ZIP_TYPE = "application/zip"

/** The suggested file name: the game's title without characters file systems refuse */
private fun archiveName(context: Context, game: Game): String =
    context.getString(R.string.detail_filename, game.title.replace(Regex("[\\\\/:*?\"<>|]"), " ").trim())

private fun exportSaves(context: Context, game: Game, uri: Uri): String = runCatching {
    val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
    val files = context.contentResolver.openOutputStream(uri)?.use {
        SaveTransfer.export(Profiles.directory(context), xuid, Profiles.name(context).orEmpty(), game.titleId, BuildConfig.GIT_TAG, it)
    } ?: error(context.getString(R.string.detail_open))
    context.getString(R.string.detail_export_ok, files)
}.getOrElse { context.getString(R.string.detail_export_failed) }

private fun importSaves(context: Context, game: Game, uri: Uri): String = runCatching {
    val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
    val files = SaveTransfer.import(Profiles.directory(context), xuid, Profiles.name(context).orEmpty(), game.titleId, BuildConfig.GIT_TAG) {
        context.contentResolver.openInputStream(uri) ?: error(context.getString(R.string.detail_open))
    }
    context.getString(R.string.detail_import_ok, files)
}.getOrElse {
    when (it) {
        is SaveTransfer.UnexpectedFile -> context.getString(R.string.detail_unexpected, it.entry)
        is SaveTransfer.EmptyArchive -> context.getString(R.string.detail_archive_empty)
        else -> context.getString(R.string.detail_import_failed)
    }
}

@Composable
private fun nameSource(source: NameSource) = when (source) {
    NameSource.PackageHeader -> stringResource(R.string.detail_package_header)
    NameSource.TitleResource -> stringResource(R.string.detail_resource)
    NameSource.FileName -> stringResource(R.string.detail_file_name)
}

@Composable
private fun imageSource(game: Game) = when {
    game.cover.isNotBlank() -> stringResource(R.string.detail_cover)
    game.icon.isNotBlank() -> stringResource(R.string.detail_icon)
    else -> stringResource(R.string.detail_none)
}
