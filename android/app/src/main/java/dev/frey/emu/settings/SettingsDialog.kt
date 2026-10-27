package dev.frey.emu.settings

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.unit.dp

/** Settings that take effect when a game starts. */
@Composable
fun SettingsDialog(settings: AppSettings, onDismiss: () -> Unit) {
    var showFps by remember { mutableStateOf(settings.showFps) }
    var showReport by remember { mutableStateOf(settings.showReport) }
    var choosingDriver by remember { mutableStateOf(false) }
    val context = LocalContext.current
    var driverName by remember {
        mutableStateOf(DriverStore(context.applicationContext).find(settings.vulkanDriver)?.name ?: "Системный")
    }
    if (choosingDriver) {
        DriverDialog(settings) {
            choosingDriver = false
            driverName = DriverStore(context.applicationContext).find(settings.vulkanDriver)?.name ?: "Системный"
        }
        return
    }
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onClick = onDismiss) { Text("Готово") } },
        title = { Text("Настройки") },
        text = {
            Column {
                Column(
                    Modifier
                        .fillMaxWidth()
                        .clickable { choosingDriver = true }
                        .padding(vertical = 8.dp),
                ) {
                    Text("Драйвер GPU", style = MaterialTheme.typography.bodyLarge)
                    Text(driverName, style = MaterialTheme.typography.bodySmall)
                }
                OptionRow(
                    title = "Показывать FPS",
                    summary = "Частота кадров игры поверх картинки",
                    checked = showFps,
                    onChange = {
                        showFps = it
                        settings.showFps = it
                    },
                )
                OptionRow(
                    title = "Отладочный отчёт",
                    summary = "Кадры, скорость CPU и нереализованное поверх игры " +
                        "(всегда пишется в Android/data/dev.frey.emu/files/report.txt)",
                    checked = showReport,
                    onChange = {
                        showReport = it
                        settings.showReport = it
                    },
                )
            }
        },
    )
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
