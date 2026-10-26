package dev.frey.emu.games

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp
import dev.frey.emu.library.Game
import dev.frey.emu.library.NameSource

@Composable
fun GameDetailsDialog(game: Game, onLaunch: () -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(game.title) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${game.format} · ${game.titleId}")
                if (game.discs > 1) Text("Диск ${game.disc} / ${game.discs}")
                Text("Название: ${nameSource(game.nameSource)}", style = MaterialTheme.typography.bodySmall)
                Text("Изображение: ${imageSource(game)}", style = MaterialTheme.typography.bodySmall)
                if (game.note.isNotBlank()) {
                    Text("Метаданные прочитаны частично: ${game.note}", style = MaterialTheme.typography.bodySmall)
                }
                Text("Эмулятор в разработке: запуск — для проверки.")
            }
        },
        confirmButton = { TextButton(onClick = onLaunch) { Text("Запустить") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Закрыть") } },
    )
}

private fun nameSource(source: NameSource) = when (source) {
    NameSource.PackageHeader -> "заголовок пакета"
    NameSource.TitleResource -> "ресурсы игры (XDBF)"
    NameSource.FileName -> "имя файла / папки"
}

private fun imageSource(game: Game) = when {
    game.cover.isNotBlank() -> "XboxUnity · обложка"
    game.icon.isNotBlank() -> "встроенная иконка"
    else -> "нет"
}
