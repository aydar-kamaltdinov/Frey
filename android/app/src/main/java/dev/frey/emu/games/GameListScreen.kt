// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.games

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.CreateNewFolder
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.SportsEsports
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.frey.emu.R
import dev.frey.emu.settings.AppLanguage
import dev.frey.emu.settings.AppLanguagePicker
import dev.frey.emu.library.Game
import dev.frey.emu.settings.AppSettings
import dev.frey.emu.settings.SettingsDialog
import dev.frey.emu.library.LibraryViewModel

private const val MAX_WARNINGS_SHOWN = 10

/** The main screen: the game library as a grid of covers. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GameListScreen(
    model: LibraryViewModel,
    onLanguage: (AppLanguage) -> Unit,
    onChooseFolder: () -> Unit,
    onLaunch: (Game) -> Unit,
) {
    var searching by rememberSaveable { mutableStateOf(false) }
    var query by rememberSaveable { mutableStateOf("") }
    var selected by remember { mutableStateOf<Game?>(null) }
    var showSettings by rememberSaveable { mutableStateOf(false) }
    val context = LocalContext.current
    val settings = remember { AppSettings(context.applicationContext) }
    var showWarnings by remember { mutableStateOf(false) }

    BackHandler(enabled = searching || model.busy) {
        if (model.busy) {
            model.cancel()
        } else {
            searching = false
            query = ""
        }
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
                title = {
                    if (searching) {
                        OutlinedTextField(
                            value = query,
                            onValueChange = { query = it },
                            singleLine = true,
                            placeholder = { Text(stringResource(R.string.search_games)) },
                            modifier = Modifier.fillMaxWidth(),
                        )
                    } else {
                        Text(stringResource(R.string.app_name), fontWeight = FontWeight.Bold)
                    }
                },
                actions = {
                    IconButton(onClick = {
                        searching = !searching
                        if (!searching) query = ""
                    }) {
                        Icon(if (searching) Icons.Outlined.Close else Icons.Outlined.Search, stringResource(R.string.search))
                    }
                    IconButton(enabled = !model.busy, onClick = onChooseFolder) {
                        Icon(Icons.Outlined.CreateNewFolder, stringResource(R.string.games_folder))
                    }
                    IconButton(
                        enabled = model.repository.root.isNotBlank(),
                        onClick = { if (model.busy) model.cancel() else model.refresh() },
                    ) {
                        Icon(
                            if (model.busy) Icons.Outlined.Close else Icons.Outlined.Refresh,
                            if (model.busy) stringResource(R.string.cancel_scan) else stringResource(R.string.refresh_library),
                        )
                    }
                    IconButton(onClick = { showSettings = true }) {
                        Icon(Icons.Outlined.Settings, stringResource(R.string.settings))
                    }
                },
            )
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding),
        ) {
            if (model.busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            StatusLine(model.status?.text(context).orEmpty(), model.warnings.size) { showWarnings = true }
            val games = model.games ?: return@Column
            val shown = games.filter {
                query.isBlank() || it.title.contains(query, true) || it.titleId.contains(query, true)
            }
            if (shown.isEmpty()) {
                EmptyLibrary(query.isNotBlank(), model.busy, onLanguage, onChooseFolder)
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Adaptive(140.dp),
                    contentPadding = PaddingValues(16.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    items(shown, key = { it.uri }) { game -> GameCard(game, onClick = { onLaunch(game) }, onLongClick = { selected = game }) }
                }
            }
        }
    }

    if (showSettings) SettingsDialog(settings, onLanguage) { showSettings = false }
    selected?.let { game ->
        GameDetailsDialog(game, onLaunch = { selected = null; onLaunch(game) }) { selected = null }
    }
    if (showWarnings) {
        AlertDialog(
            onDismissRequest = { showWarnings = false },
            title = { Text(stringResource(R.string.library_notes)) },
            text = {
                Text(
                    model.warnings.take(MAX_WARNINGS_SHOWN).joinToString("\n\n") { it.text(context) },
                    modifier = Modifier.verticalScroll(rememberScrollState()),
                )
            },
            confirmButton = { TextButton(onClick = { showWarnings = false }) { Text(stringResource(R.string.close)) } },
        )
    }
}

@Composable
private fun StatusLine(status: String, warnings: Int, onShowWarnings: () -> Unit) {
    if (status.isBlank() && warnings == 0) return
    Row(
        Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            status,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier
                .weight(1f)
                .padding(vertical = 8.dp),
        )
        if (warnings > 0) TextButton(onClick = onShowWarnings) { Text(stringResource(R.string.notes_count, warnings)) }
    }
}

@Composable
private fun EmptyLibrary(
    searching: Boolean,
    busy: Boolean,
    onLanguage: (AppLanguage) -> Unit,
    onChooseFolder: () -> Unit,
) {
    Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), contentAlignment = Alignment.Center) {
        Column(
            Modifier
                .widthIn(max = 440.dp)
                .padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            if (!searching && !busy) {
                AppLanguagePicker(onLanguage)
                Spacer(Modifier.height(20.dp))
            }
            if (LocalConfiguration.current.screenHeightDp >= 480) {
                Icon(
                    Icons.Outlined.SportsEsports,
                    contentDescription = null,
                    modifier = Modifier.size(64.dp),
                    tint = MaterialTheme.colorScheme.primary,
                )
                Spacer(Modifier.height(20.dp))
            }
            val title = when {
                searching -> stringResource(R.string.no_results)
                busy -> stringResource(R.string.looking)
                else -> stringResource(R.string.library)
            }
            Text(title, style = MaterialTheme.typography.headlineSmall)
            Spacer(Modifier.height(10.dp))
            Text(
                if (searching) {
                    stringResource(R.string.try_search)
                } else {
                    stringResource(R.string.add_folder)
                },
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (!searching) {
                Spacer(Modifier.height(20.dp))
                Button(onClick = onChooseFolder, enabled = !busy) { Text(stringResource(R.string.choose_folder)) }
            }
        }
    }
}
