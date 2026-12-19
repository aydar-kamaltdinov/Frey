// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.TextFieldValue
import dev.frey.emu.R
import dev.frey.emu.core.NativeCore
import java.io.File

/** Gamertags hold at most 15 characters (XUSER_NAME_SIZE 16 with the terminator). */
const val GAMERTAG_LENGTH = 15

/**
 * The player's profile: the name games sign in with, its settings and the games' saves, kept in
 * the app's files directory (removed with the app).
 */
object Profiles {
    fun directory(context: Context): File =
        File(context.getExternalFilesDir(null) ?: context.filesDir, "profiles")

    /** The profile's name; null before one is made. */
    fun name(context: Context): String? = NativeCore.profileName(directory(context).absolutePath)

    fun create(context: Context, name: String): Boolean =
        NativeCore.createProfile(directory(context).absolutePath, name)

    fun rename(context: Context, name: String): Boolean =
        NativeCore.renameProfile(directory(context).absolutePath, name)

    fun delete(context: Context): Boolean = NativeCore.deleteProfile(directory(context).absolutePath)

    /** The profile's XUID (16 hex digits); null before one is made. */
    fun xuid(context: Context): String? = NativeCore.profileXuid(directory(context).absolutePath)

    /** Signs in the profile [xuid] named [name] (made if new): saves imported keep their owner. */
    fun signIn(context: Context, xuid: String, name: String): Boolean =
        NativeCore.signInProfile(directory(context).absolutePath, xuid, name)
}

/**
 * A profile name typed with the system keyboard: [onAnswer] gets the trimmed name, or null when
 * the player cancels (or dismisses the dialog).
 */
@Composable
fun ProfileNameDialog(
    title: String,
    message: String,
    confirmLabel: String,
    initial: String = "",
    onAnswer: (name: String?) -> Unit,
) {
    var name by remember { mutableStateOf(TextFieldValue(initial, TextRange(initial.length))) }
    val focus = remember { FocusRequester() }
    val accept = { if (name.text.isNotBlank()) onAnswer(name.text.trim()) }
    AlertDialog(
        onDismissRequest = { onAnswer(null) },
        title = { Text(title) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(message)
                OutlinedTextField(
                    value = name,
                    onValueChange = { value ->
                        name = if (value.text.length <= GAMERTAG_LENGTH) value else name
                    },
                    placeholder = { Text(stringResource(R.string.pref_name, GAMERTAG_LENGTH)) },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { accept() }),
                    modifier = Modifier.focusRequester(focus),
                )
            }
        },
        confirmButton = {
            TextButton(onClick = accept, enabled = name.text.isNotBlank()) { Text(confirmLabel) }
        },
        dismissButton = { TextButton(onClick = { onAnswer(null) }) { Text(stringResource(R.string.pref_cancel)) } },
    )
    // The field takes the focus, which opens the system keyboard
    LaunchedEffect(Unit) { focus.requestFocus() }
}

/**
 * The profile row's dialog: make a profile when there is none; otherwise rename it (its saves
 * stay) or delete it with its saves, after a confirmation. [onChanged] gets the new name (null:
 * no profile now).
 */
@Composable
fun ProfileDialog(context: Context, current: String?, onChanged: (String?) -> Unit, onDismiss: () -> Unit) {
    var renaming by remember { mutableStateOf(false) }
    var confirmingDelete by remember { mutableStateOf(false) }
    when {
        current == null -> ProfileNameDialog(
            title = stringResource(R.string.pref_new_profile),
            message = stringResource(R.string.pref_new_hint),
            confirmLabel = stringResource(R.string.pref_create),
        ) { name ->
            if (name != null && Profiles.create(context, name)) onChanged(Profiles.name(context))
            onDismiss()
        }
        renaming -> ProfileNameDialog(
            title = stringResource(R.string.pref_rename_profile),
            message = stringResource(R.string.pref_rename_hint),
            confirmLabel = stringResource(R.string.pref_rename),
            initial = current,
        ) { name ->
            if (name != null && Profiles.rename(context, name)) onChanged(Profiles.name(context))
            onDismiss()
        }
        confirmingDelete -> AlertDialog(
            onDismissRequest = onDismiss,
            title = { Text(stringResource(R.string.pref_delete_profile)) },
            text = { Text(stringResource(R.string.pref_delete_warning, current)) },
            confirmButton = {
                TextButton(onClick = {
                    if (Profiles.delete(context)) onChanged(null)
                    onDismiss()
                }) { Text(stringResource(R.string.pref_delete), color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.pref_cancel)) } },
        )
        else -> AlertDialog(
            onDismissRequest = onDismiss,
            title = { Text(stringResource(R.string.pref_profile)) },
            text = { Text(stringResource(R.string.pref_sign_in, current)) },
            confirmButton = { TextButton(onClick = { renaming = true }) { Text(stringResource(R.string.pref_rename)) } },
            dismissButton = {
                TextButton(onClick = { confirmingDelete = true }) {
                    Text(stringResource(R.string.pref_delete), color = MaterialTheme.colorScheme.error)
                }
            },
        )
    }
}
