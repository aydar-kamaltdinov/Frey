package dev.frey.emu

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import dev.frey.emu.games.GameListScreen
import dev.frey.emu.library.Game
import dev.frey.emu.library.LibraryViewModel
import dev.frey.emu.run.RunScreen
import dev.frey.emu.run.dumpPath
import dev.frey.emu.ui.theme.FreyTheme

class MainActivity : ComponentActivity() {
    private val library: LibraryViewModel by viewModels()

    /** Games directory through SAF; the read grant is kept across restarts. */
    private val chooseFolder = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }.onSuccess {
            library.select(uri.toString())
        }.onFailure {
            Toast.makeText(this, "Не удалось сохранить доступ к каталогу", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            FreyTheme {
                var running by rememberSaveable { mutableStateOf<String?>(null) }
                val path = running
                if (path != null) {
                    RunScreen(path, onBack = { running = null })
                } else {
                    GameListScreen(
                        library,
                        onChooseFolder = { chooseFolder.launch(null) },
                        onLaunch = { game -> launchPath(game)?.let { running = it } },
                    )
                }
            }
        }
    }

    /**
     * The dump path of [game] for the core, or null after asking for what is missing: the core
     * reads dumps by path, which needs the all-files access grant.
     */
    private fun launchPath(game: Game): String? {
        if (!Environment.isExternalStorageManager()) {
            Toast.makeText(this, "Нужен доступ ко всем файлам: игры читаются по путям", Toast.LENGTH_LONG).show()
            startActivity(
                Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")),
            )
            return null
        }
        return dumpPath(game.uri) ?: run {
            Toast.makeText(this, "Не удалось найти путь к игре", Toast.LENGTH_LONG).show()
            null
        }
    }
}
