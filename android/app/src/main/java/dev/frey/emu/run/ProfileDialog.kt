// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.compose.runtime.Composable
import androidx.compose.ui.res.stringResource
import dev.frey.emu.R
import androidx.compose.runtime.key
import dev.frey.emu.settings.ProfileNameDialog

/**
 * The console's sign-in UI as the game asks for it: a new local profile's name, typed with the
 * system keyboard. Create signs the profile in (and keeps it for the next runs); Cancel (or
 * dismissing) leaves the game without a new profile, as closing the console's UI would.
 */
@Composable
fun SigninDialog(id: Long, onAnswer: (name: String?) -> Unit) {
    key(id) {
        ProfileNameDialog(
            title = stringResource(R.string.run_new_profile),
            message = stringResource(R.string.run_sign_in),
            confirmLabel = stringResource(R.string.run_create),
            onAnswer = onAnswer,
        )
    }
}

/**
 * Asked before a game starts when no profile exists yet: games sign in with it and keep their
 * saves with it. Null: the player cancelled (the game does not start).
 */
@Composable
fun FirstProfileDialog(onAnswer: (name: String?) -> Unit) {
    ProfileNameDialog(
        title = stringResource(R.string.run_create_profile),
        message = stringResource(R.string.run_profile_hint),
        confirmLabel = stringResource(R.string.run_create),
        onAnswer = onAnswer,
    )
}
