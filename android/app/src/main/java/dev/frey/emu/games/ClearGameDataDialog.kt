// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.games

import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ButtonDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import dev.frey.emu.R
import dev.frey.emu.library.Game
import dev.frey.emu.library.GameData
import dev.frey.emu.library.SaveTransfer
import dev.frey.emu.settings.Profiles
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun ClearGameDataDialog(game: Game, onCancel: () -> Unit, onResult: (Int) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var deleting by remember { mutableStateOf(false) }

    fun delete() {
        if (deleting) return
        deleting = true
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val xuid = Profiles.xuid(context) ?: SaveTransfer.NO_PROFILE_XUID
                    GameData(Profiles.directory(context), xuid, game.titleId).clear()
                }
            }
            onResult(if (result.isSuccess) R.string.detail_clear_ok else R.string.detail_clear_failed)
        }
    }

    AlertDialog(
        onDismissRequest = { if (!deleting) onCancel() },
        title = { Text(stringResource(R.string.detail_clear_title, game.title)) },
        text = {
            Text(stringResource(R.string.detail_clear_warning), Modifier.verticalScroll(rememberScrollState()))
        },
        // Keep the safe action on the right, in Material's trailing slot.
        confirmButton = {
            TextButton(onClick = onCancel, enabled = !deleting) { Text(stringResource(R.string.detail_cancel)) }
        },
        dismissButton = {
            TextButton(
                onClick = ::delete,
                enabled = !deleting,
                colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
            ) { Text(stringResource(R.string.pref_delete)) }
        },
    )
}
