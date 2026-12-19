// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import dev.frey.emu.R

/**
 * The Vulkan driver for games: the system's or one installed from a zip (`meta.json` and the
 * library, as Turnip builds come); a new zip is installed from here.
 */
@Composable
fun DriverDialog(selected: String, onSelect: (String) -> Unit, onDismiss: () -> Unit) {
    val context = LocalContext.current
    var drivers by remember { mutableStateOf(Drivers.installed(context)) }
    var message by remember { mutableStateOf<String?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri ?: return@rememberLauncherForActivityResult
        when (val result = Drivers.installZip(context, uri)) {
            is DriverResult.Ok -> {
                drivers = Drivers.installed(context)
                onSelect(result.driver.id)
                message = context.getString(R.string.pref_installed, result.driver.name)
            }
            is DriverResult.Error -> message = result.message(context)
        }
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.pref_done)) } },
        title = { Text(stringResource(R.string.pref_driver)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                DriverRow(name = stringResource(R.string.pref_system), detail = stringResource(R.string.pref_driver_detail), chosen = selected.isEmpty(), onClick = { onSelect("") })
                for (driver in drivers) {
                    DriverRow(
                        name = driver.name,
                        detail = driver.version,
                        chosen = driver.id == selected,
                        onClick = { onSelect(driver.id) },
                        onRemove = {
                            Drivers.remove(context, driver.id)
                            drivers = Drivers.installed(context)
                            if (driver.id == selected) onSelect("")
                        },
                    )
                }
                message?.let { Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(top = 8.dp)) }
                TextButton(onClick = { picker.launch(arrayOf("application/zip", "application/octet-stream")) }, modifier = Modifier.padding(top = 8.dp)) {
                    Text(stringResource(R.string.pref_install))
                }
            }
        },
    )
}

@Composable
private fun DriverRow(name: String, detail: String, chosen: Boolean, onClick: () -> Unit, onRemove: (() -> Unit)? = null) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(vertical = 8.dp),
    ) {
        RadioButton(selected = chosen, onClick = null, modifier = Modifier.padding(end = 8.dp))
        Column(Modifier.weight(1f)) {
            Text(name, style = MaterialTheme.typography.bodyLarge)
            if (detail.isNotEmpty()) {
                Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        if (onRemove != null) {
            TextButton(onClick = onRemove) { Text(stringResource(R.string.pref_remove)) }
        }
    }
}

/** Turnip's flags (`TU_DEBUG`, comma separated). */
@Composable
fun TuDebugDialog(current: String, onSave: (String) -> Unit, onDismiss: () -> Unit) {
    var text by remember { mutableStateOf(current) }
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = {
            TextButton(onClick = {
                onSave(text.split(',').map { it.trim() }.filter { it.isNotEmpty() }.joinToString(","))
                onDismiss()
            }) { Text(stringResource(R.string.pref_save)) }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.pref_cancel)) } },
        title = { Text("TU_DEBUG") },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                singleLine = true,
                placeholder = { Text("gmem,nolrz") },
            )
        },
    )
}
