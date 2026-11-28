// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

/**
 * Neutral surfaces with a restrained golden-autumn accent (Obsidian "Frey/07 Интерфейс").
 */
object FreyColors {
    val Background = Color(0xFF11151B)
    val Surface = Color(0xFF19202A)
    val SurfaceHigh = Color(0xFF212A35)
    val Text = Color(0xFFE2E8EF)
    val TextMuted = Color(0xFFB9C4D0)
    val Outline = Color(0xFF46515E)
    val Gold = Color(0xFFE8C582)
    val OnGold = Color(0xFF322510)
    val Autumn = Color(0xFFD6A173)
}

private val scheme = darkColorScheme(
    primary = FreyColors.Gold,
    onPrimary = FreyColors.OnGold,
    secondary = FreyColors.Autumn,
    onSecondary = FreyColors.OnGold,
    background = FreyColors.Background,
    surface = FreyColors.Surface,
    surfaceContainer = FreyColors.Surface,
    surfaceContainerHigh = FreyColors.SurfaceHigh,
    onBackground = FreyColors.Text,
    onSurface = FreyColors.Text,
    onSurfaceVariant = FreyColors.TextMuted,
    outline = FreyColors.Outline,
)

@Composable
fun FreyTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = scheme, content = content)
}
