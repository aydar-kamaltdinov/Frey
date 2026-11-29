// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.compose.runtime.Composable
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
            title = "New profile",
            message = "The game asks to sign in. Enter a player name.",
            confirmLabel = "Create",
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
        title = "Create a profile",
        message = "Games sign in with this name and keep their saves with it. " +
            "It can be renamed later in the settings.",
        confirmLabel = "Create",
        onAnswer = onAnswer,
    )
}
