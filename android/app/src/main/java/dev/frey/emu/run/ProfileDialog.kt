// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.text.input.ImeAction

/** Gamertags hold at most 15 characters (XUSER_NAME_SIZE 16 with the terminator). */
private const val GAMERTAG_LENGTH = 15

/**
 * The console's sign-in UI as the game asks for it: a new local profile's name, typed with the
 * system keyboard. Create signs the profile in; Cancel (or
 * dismissing) leaves the game without a new profile, as closing the console's UI would.
 */
@Composable
fun ProfileDialog(id: Long, onAnswer: (name: String?) -> Unit) {
    var name by remember(id) { mutableStateOf("") }
    val focus = remember { FocusRequester() }
    val accept = { if (name.isNotBlank()) onAnswer(name.trim()) }
    AlertDialog(
        onDismissRequest = { onAnswer(null) },
        title = { Text("New profile") },
        text = {
            Column {
                Text("The game asks to sign in. Enter a player name.")
                OutlinedTextField(
                    value = name,
                    onValueChange = { value -> name = value.take(GAMERTAG_LENGTH) },
                    placeholder = { Text("Name (up to $GAMERTAG_LENGTH characters)") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { accept() }),
                    modifier = Modifier.focusRequester(focus),
                )
            }
        },
        confirmButton = {
            TextButton(onClick = accept, enabled = name.isNotBlank()) { Text("Create") }
        },
        dismissButton = { TextButton(onClick = { onAnswer(null) }) { Text("Cancel") } },
    )
    // The field takes the focus, which opens the system keyboard
    LaunchedEffect(id) { focus.requestFocus() }
}
