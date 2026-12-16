// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import androidx.compose.foundation.basicMarquee
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import dev.frey.emu.BuildConfig

/** Share of the screen's width the settings dialog takes */
private const val DIALOG_SCREEN_SHARE = 0.8f
/** The widest a chosen value is shown; a longer one scrolls in place */
private val CHOICE_WIDTH = 150.dp
/** How long a scrolling value stands still before each pass */
private const val CHOICE_SCROLL_PAUSE_MS = 2000

private const val AUTHOR = "Aydar Kamaltdinov"
/** Where the author can be supported: the address opened and the text shown for it */
private const val SUPPORT_URL = "https://boosty.to/aydar.kamaltdinov"
private const val SUPPORT_NAME = "boosty.to"

/** Settings that take effect when a game starts. */
@Composable
fun SettingsDialog(settings: AppSettings, onDismiss: () -> Unit) {
    var showFps by remember { mutableStateOf(settings.showFps) }
    var showReport by remember { mutableStateOf(settings.showReport) }
    val context = LocalContext.current
    var gpuDriver by remember { mutableStateOf(settings.vulkanDriver.orEmpty()) }
    var choosingDriver by remember { mutableStateOf(false) }
    var tuDebug by remember { mutableStateOf(settings.tuDebug) }
    var editingTuDebug by remember { mutableStateOf(false) }
    if (editingTuDebug) {
        TuDebugDialog(
            current = tuDebug,
            onSave = {
                tuDebug = it
                settings.tuDebug = it
            },
            onDismiss = { editingTuDebug = false },
        )
    }
    var profileName by remember { mutableStateOf(Profiles.name(context)) }
    var editingProfile by remember { mutableStateOf(false) }
    if (editingProfile) {
        ProfileDialog(
            context = context,
            current = profileName,
            onChanged = { profileName = it },
            onDismiss = { editingProfile = false },
        )
    }
    var recordedFrames by remember { mutableStateOf(settings.recordedFrames) }
    var choosingRecordedFrames by remember { mutableStateOf(false) }
    if (choosingRecordedFrames) {
        RecordedFramesDialog(
            selected = recordedFrames,
            onSelect = {
                recordedFrames = it
                settings.recordedFrames = it
            },
            onDismiss = { choosingRecordedFrames = false },
        )
    }
    var showAbout by remember { mutableStateOf(false) }
    if (showAbout) {
        AboutDialog(onDismiss = { showAbout = false })
    }
    if (choosingDriver) {
        DriverDialog(
            selected = gpuDriver,
            onSelect = {
                gpuDriver = it
                settings.vulkanDriver = it
            },
            onDismiss = { choosingDriver = false },
        )
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false),
        modifier = Modifier.fillMaxWidth(DIALOG_SCREEN_SHARE),
        confirmButton = { TextButton(onClick = onDismiss) { Text("Done") } },
        title = { Text("Settings") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                ChoiceRow(
                    title = "Profile",
                    summary = "The name games sign in with; its saves are kept with it. " +
                        "Tap to create, rename or delete",
                    choice = profileName ?: "Not created",
                    onClick = { editingProfile = true },
                )
                ChoiceRow(
                    title = "GPU driver",
                    summary = "Tap to choose the system driver or an installed one (a Turnip zip)",
                    choice = Drivers.installed(context).firstOrNull { it.id == gpuDriver }?.name ?: "System",
                    onClick = { choosingDriver = true },
                )
                ChoiceRow(
                    title = "TU_DEBUG",
                    summary = "Tap to enter Turnip flags, comma separated (gmem,nolrz); for an installed driver",
                    choice = tuDebug.ifEmpty { "None" },
                    onClick = { editingTuDebug = true },
                )
                OptionRow(
                    title = "Show FPS",
                    summary = "The game's frame rate over the picture",
                    checked = showFps,
                    onChange = {
                        showFps = it
                        settings.showFps = it
                    },
                )
                OptionRow(
                    title = "Debug report",
                    summary = "Frames, CPU speed and unimplemented features over the game " +
                        "(always written to Android/data/dev.frey.emu/files/report.txt)",
                    checked = showReport,
                    onChange = {
                        showReport = it
                        settings.showReport = it
                    },
                )
                ChoiceRow(
                    title = "Recorded frames",
                    summary = "Frames the game menu's Record frames writes after its snapshot " +
                        "(into Android/data/dev.frey.emu/files/recordings, for frey-replay)",
                    choice = recordedFrames.toString(),
                    onClick = { choosingRecordedFrames = true },
                )
                for (enhancement in Enhancements.all) {
                    var on by remember { mutableStateOf(Enhancements.isOn(context, enhancement)) }
                    OptionRow(
                        title = enhancement.name,
                        summary = "Enhancement beyond the console: ${enhancement.description}",
                        checked = on,
                        onChange = {
                            on = it
                            Enhancements.setOn(context, enhancement, it)
                        },
                    )
                }
                ChoiceRow(
                    title = "About",
                    summary = "Author and version",
                    choice = BuildConfig.GIT_TAG,
                    onClick = { showAbout = true },
                )
            }
        },
    )
}

/** The frame count of a recording, one of [AppSettings.RECORDED_FRAMES_CHOICES]. */
@Composable
private fun RecordedFramesDialog(selected: Int, onSelect: (Int) -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
        title = { Text("Recorded frames") },
        text = {
            Column {
                for (frames in AppSettings.RECORDED_FRAMES_CHOICES) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable {
                                onSelect(frames)
                                onDismiss()
                            }
                            .padding(vertical = 4.dp),
                    ) {
                        RadioButton(selected = frames == selected, onClick = null)
                        Text(frames.toString(), modifier = Modifier.padding(start = 12.dp))
                    }
                }
            }
        },
    )
}

/** Who made the emulator and which source this build is: the Git tag and commit. */
@Composable
private fun AboutDialog(onDismiss: () -> Unit) {
    val links = LocalUriHandler.current
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } },
        title = { Text("About Frey") },
        text = {
            Column {
                Text("Author: $AUTHOR")
                Text("Version: ${BuildConfig.GIT_TAG} (${BuildConfig.GIT_COMMIT})")
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Support: ")
                    Text(
                        SUPPORT_NAME,
                        color = MaterialTheme.colorScheme.primary,
                        textDecoration = TextDecoration.Underline,
                        modifier = Modifier.clickable { links.openUri(SUPPORT_URL) },
                    )
                }
            }
        },
    )
}

/** A setting chosen in its own dialog: a tap opens it. */
@Composable
private fun ChoiceRow(title: String, summary: String, choice: String, onClick: () -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(vertical = 8.dp),
    ) {
        Column(Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(summary, style = MaterialTheme.typography.bodySmall)
        }
        Text(
            choice,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.primary,
            maxLines = 1,
            modifier = Modifier
                .widthIn(max = CHOICE_WIDTH)
                .basicMarquee(
                    iterations = Int.MAX_VALUE,
                    initialDelayMillis = CHOICE_SCROLL_PAUSE_MS,
                    repeatDelayMillis = CHOICE_SCROLL_PAUSE_MS,
                ),
        )
    }
}

@Composable
private fun OptionRow(title: String, summary: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 8.dp),
    ) {
        Column(Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(summary, style = MaterialTheme.typography.bodySmall)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
