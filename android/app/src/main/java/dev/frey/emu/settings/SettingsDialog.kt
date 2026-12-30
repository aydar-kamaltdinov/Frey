// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.DialogProperties
import dev.frey.emu.BuildConfig
import dev.frey.emu.R

/** Share of the screen's width the settings dialog takes */
private const val DIALOG_SCREEN_SHARE = 0.8f
private const val AUTHOR = "Aydar Kamaltdinov"
/** Where the author can be supported: the address opened and the text shown for it */
private const val SUPPORT_URL = "https://boosty.to/aydar.kamaltdinov"
private const val SUPPORT_NAME = "boosty.to"

/** Settings that take effect when a game starts. */
@Composable
fun SettingsDialog(settings: AppSettings, onLanguage: (AppLanguage) -> Unit, onDismiss: () -> Unit) {
    var displayMode by remember { mutableStateOf(settings.displayMode) }
    var monitoring by remember { mutableStateOf(settings.monitoring) }
    var showReport by remember { mutableStateOf(settings.showReport) }
    var synchronousJit by remember { mutableStateOf(settings.synchronousJit) }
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
        confirmButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.pref_done)) } },
        title = { Text(stringResource(R.string.settings)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                AppLanguagePicker(onLanguage)
                ChoiceRow(
                    title = stringResource(R.string.pref_profile),
                    summary = stringResource(R.string.pref_profile_hint),
                    choice = profileName ?: stringResource(R.string.pref_no_profile),
                    onClick = { editingProfile = true },
                )
                ChoiceRow(
                    title = stringResource(R.string.pref_driver),
                    summary = stringResource(R.string.pref_driver_hint),
                    choice = Drivers.installed(context).firstOrNull { it.id == gpuDriver }?.name ?: stringResource(R.string.pref_system),
                    onClick = { choosingDriver = true },
                )
                ChoiceRow(
                    title = "TU_DEBUG",
                    summary = stringResource(R.string.pref_flags_hint),
                    choice = tuDebug.ifEmpty { stringResource(R.string.pref_none) },
                    onClick = { editingTuDebug = true },
                )
                OptionRow(
                    title = stringResource(R.string.pref_synchronous_jit),
                    summary = stringResource(R.string.pref_synchronous_jit_hint),
                    checked = synchronousJit,
                    onChange = {
                        synchronousJit = it
                        settings.synchronousJit = it
                    },
                )
                DisplayModeRow(displayMode) {
                    displayMode = it
                    settings.displayMode = it
                }
                MonitoringRow(monitoring) {
                    monitoring = it
                    settings.monitoring = it
                }
                OptionRow(
                    title = stringResource(R.string.pref_debug),
                    summary = stringResource(R.string.pref_debug_hint),
                    checked = showReport,
                    onChange = {
                        showReport = it
                        settings.showReport = it
                    },
                )
                ChoiceRow(
                    title = stringResource(R.string.pref_frames),
                    summary = stringResource(R.string.pref_frames_hint),
                    choice = recordedFrames.toString(),
                    onClick = { choosingRecordedFrames = true },
                )
                for (enhancement in Enhancements.all) {
                    val warmup = enhancement.id == "shader-warmup-retry"
                    var on by remember { mutableStateOf(Enhancements.isOn(context, enhancement)) }
                    OptionRow(
                        title = if (warmup) stringResource(R.string.pref_warmup) else enhancement.name,
                        summary = if (warmup) stringResource(R.string.pref_warmup_hint) else enhancement.description,
                        checked = on,
                        onChange = {
                            on = it
                            Enhancements.setOn(context, enhancement, it)
                        },
                    )
                }
                AboutSection()
            }
        },
    )
}

/** Localized choices shared by the library and the running game. */
interface ModeOption {
    val label: Int
    val description: Int
}

@Composable
internal fun MonitoringRow(mode: MonitoringMode, onSelect: (MonitoringMode) -> Unit) {
    ModeRow(stringResource(R.string.monitoring), MonitoringMode.entries, mode, onSelect)
}

@Composable
internal fun DisplayModeRow(mode: DisplayMode, onSelect: (DisplayMode) -> Unit) {
    ModeRow(stringResource(R.string.pref_display_mode), DisplayMode.entries, mode, onSelect)
}

@Composable
private fun <T : ModeOption> ModeRow(title: String, options: List<T>, mode: T, onSelect: (T) -> Unit) {
    var choosing by remember { mutableStateOf(false) }
    ChoiceRow(
        title = title,
        summary = stringResource(mode.description),
        choice = stringResource(mode.label),
        onClick = { choosing = true },
    )
    if (!choosing) return
    AlertDialog(
        onDismissRequest = { choosing = false },
        title = { Text(title) },
        confirmButton = { TextButton(onClick = { choosing = false }) { Text(stringResource(R.string.pref_cancel)) } },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()).selectableGroup()) {
                for (option in options) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth()
                            .selectable(selected = mode == option, role = Role.RadioButton) {
                                onSelect(option)
                                choosing = false
                            }
                            .padding(vertical = 8.dp),
                    ) {
                        RadioButton(selected = mode == option, onClick = null)
                        Column(Modifier.padding(start = 12.dp)) {
                            Text(stringResource(option.label), style = MaterialTheme.typography.bodyLarge)
                            Text(stringResource(option.description), style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        },
    )
}

/** The frame count of a recording, one of [AppSettings.RECORDED_FRAMES_CHOICES]. */
@Composable
private fun RecordedFramesDialog(selected: Int, onSelect: (Int) -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.pref_close)) } },
        title = { Text(stringResource(R.string.pref_frames)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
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
private fun AboutSection() {
    val links = LocalUriHandler.current
    Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
        Text(stringResource(R.string.pref_about), style = MaterialTheme.typography.titleMedium)
        Text(stringResource(R.string.pref_author, AUTHOR))
        Text(stringResource(R.string.pref_version, BuildConfig.GIT_TAG, BuildConfig.GIT_COMMIT))
        Text(
            stringResource(R.string.pref_support, SUPPORT_NAME),
            color = MaterialTheme.colorScheme.primary,
            textDecoration = TextDecoration.Underline,
            modifier = Modifier.clickable { links.openUri(SUPPORT_URL) }.padding(vertical = 14.dp),
        )
    }
}

/** A setting chosen in its own dialog: a tap opens it. */
@Composable
private fun ChoiceRow(title: String, summary: String, choice: String, onClick: () -> Unit) {
    Column(Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = 8.dp)) {
        Text(title, style = MaterialTheme.typography.bodyLarge)
        Text(choice, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary)
        Text(summary, style = MaterialTheme.typography.bodySmall)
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
