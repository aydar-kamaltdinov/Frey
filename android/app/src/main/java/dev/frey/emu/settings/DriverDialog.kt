package dev.frey.emu.settings

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The Vulkan driver games render with: the system's or one the user added (a zip package as
 * Eden takes); a new package joins the list and becomes the chosen one.
 */
@Composable
fun DriverDialog(settings: AppSettings, onDismiss: () -> Unit) {
    val context = LocalContext.current
    val store = remember { DriverStore(context.applicationContext) }
    var drivers by remember { mutableStateOf(store.installed()) }
    var chosen by remember { mutableStateOf(store.find(settings.vulkanDriver)?.id) }
    var message by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    fun choose(id: String?) {
        chosen = id
        settings.vulkanDriver = id
    }

    val pick = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        message = "Устанавливается…"
        scope.launch {
            val result = withContext(Dispatchers.IO) { store.install(uri) }
            result
                .onSuccess { driver ->
                    drivers = store.installed()
                    choose(driver.id)
                    message = "Установлен: ${driver.name}"
                }
                .onFailure { message = "Не установлен: ${it.message}" }
        }
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text("Готово") } },
        dismissButton = {
            TextButton(onClick = { pick.launch(arrayOf("application/zip", "application/octet-stream")) }) {
                Text("Добавить драйвер…")
            }
        },
        title = { Text("Драйвер GPU") },
        text = {
            Column(Modifier.heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                DriverRow(
                    title = "Системный",
                    summary = "Драйвер Vulkan из прошивки устройства",
                    selected = chosen == null,
                    onSelect = { choose(null) },
                    onRemove = null,
                )
                for (driver in drivers) {
                    DriverRow(
                        title = driver.name,
                        summary = listOf(driver.version, driver.description)
                            .filter { it.isNotBlank() }
                            .joinToString(" — "),
                        selected = chosen == driver.id,
                        onSelect = { choose(driver.id) },
                        onRemove = {
                            store.remove(driver)
                            if (chosen == driver.id) choose(null)
                            drivers = store.installed()
                        },
                    )
                }
                message?.let {
                    Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(top = 8.dp))
                }
                Text(
                    "Применяется при запуске игры. Пакет — zip с meta.json и библиотекой драйвера " +
                        "(например, Turnip), как для Eden.",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }
        },
    )
}

@Composable
private fun DriverRow(
    title: String,
    summary: String,
    selected: Boolean,
    onSelect: () -> Unit,
    onRemove: (() -> Unit)?,
) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onSelect)
            .padding(vertical = 4.dp),
    ) {
        RadioButton(selected = selected, onClick = onSelect)
        Column(Modifier.weight(1f).padding(horizontal = 8.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            if (summary.isNotBlank()) {
                Text(summary, style = MaterialTheme.typography.bodySmall, maxLines = 3)
            }
        }
        if (onRemove != null) {
            IconButton(onClick = onRemove) { Icon(Icons.Filled.Delete, contentDescription = "Удалить") }
        }
    }
}
