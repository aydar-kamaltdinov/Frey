// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.games

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp
import dev.frey.emu.library.Game
import dev.frey.emu.library.NameSource

@Composable
fun GameDetailsDialog(game: Game, onLaunch: () -> Unit, onDismiss: () -> Unit) {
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
                Text("The emulator is in development: games may not work.")
            }
        },
        confirmButton = { TextButton(onClick = onLaunch) { Text("Launch") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Close") } },
    )
}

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
