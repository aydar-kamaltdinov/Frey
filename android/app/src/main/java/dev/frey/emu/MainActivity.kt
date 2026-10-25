package dev.frey.emu

import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import dev.frey.emu.games.GameListScreen
import dev.frey.emu.library.LibraryViewModel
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
                GameListScreen(library, onChooseFolder = { chooseFolder.launch(null) })
            }
        }
    }
}
