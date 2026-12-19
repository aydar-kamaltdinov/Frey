// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu

import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import dev.frey.emu.core.NativeCore
import dev.frey.emu.games.GameListScreen
import dev.frey.emu.library.Game
import dev.frey.emu.library.LibraryViewModel
import dev.frey.emu.run.RunScreen
import dev.frey.emu.run.dumpPath
import dev.frey.emu.settings.AppLanguage
import dev.frey.emu.settings.AppSettings
import dev.frey.emu.settings.GameLanguages
import dev.frey.emu.ui.theme.FreyTheme
import java.util.Locale

/** Intent extra: the installed driver (`Drivers` id, "" for the system's) for this launch's runs. */
const val EXTRA_DRIVER = "driver"

/**
 * Intent extra: a driver zip the app can read (for example pushed into its files folder) to
 * install and use for this launch's runs.
 */
const val EXTRA_DRIVER_ZIP = "driver_zip"

/** Intent extra: Turnip flags (`TU_DEBUG`) for this launch in place of the settings' ("" for none). */
const val EXTRA_TU_DEBUG = "tu_debug"

/** Options of this launch given by intent extras (scripted runs), over the settings. */
object LaunchOptions {
    /** See [EXTRA_DRIVER]; null: the settings decide. */
    var driver: String? = null

    /** See [EXTRA_TU_DEBUG]; null: the settings decide. */
    var tuDebug: String? = null
}

class MainActivity : ComponentActivity() {
    private val library: LibraryViewModel by viewModels()

    override fun attachBaseContext(base: Context) {
        super.attachBaseContext(base)
        val language = AppSettings(base).language
        // Override only the locale. Screen size and rotation still follow the device.
        applyOverrideConfiguration(Configuration().apply { setLocale(Locale.forLanguageTag(language.tag)) })
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            WindowCompat.getInsetsController(window, window.decorView).apply {
                systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
                hide(WindowInsetsCompat.Type.systemBars())
            }
        }
    }

    /** Games directory through SAF; the read grant is kept across restarts. */
    private val chooseFolder = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }.onSuccess {
            library.select(uri.toString())
        }.onFailure {
            Toast.makeText(this, R.string.folder_access_error, Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // ... --es driver "<installed id>" or --es driver_zip "<path of a zip the app can read>"
        LaunchOptions.driver = intent?.getStringExtra(EXTRA_DRIVER)
        LaunchOptions.tuDebug = intent?.getStringExtra(EXTRA_TU_DEBUG)
        intent?.getStringExtra(EXTRA_DRIVER_ZIP)?.let { path ->
            when (val result = dev.frey.emu.settings.Drivers.installZip(this, java.io.File(path))) {
                is dev.frey.emu.settings.DriverResult.Ok -> LaunchOptions.driver = result.driver.id
                is dev.frey.emu.settings.DriverResult.Error -> android.util.Log.w("frey", "driver zip $path: ${result.message(this)}")
            }
        }
        val displays = getSystemService(android.hardware.display.DisplayManager::class.java)
        displays.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.let { display ->
            NativeCore.setDisplayRefreshRate(kotlin.math.round(display.refreshRate).toInt())
        }
        enableEdgeToEdge()
        setContent {
            FreyTheme {
                var running by rememberSaveable { mutableStateOf<String?>(null) }
                var gameLanguage by rememberSaveable { mutableStateOf(0) }
                val path = running
                LaunchedEffect(path) {
                    requestedOrientation = if (path == null) {
                        ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR
                    } else {
                        ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
                    }
                }
                if (path != null) {
                    RunScreen(path, gameLanguage, onBack = { running = null })
                } else {
                    GameListScreen(
                        library,
                        onLanguage = ::selectLanguage,
                        onChooseFolder = { chooseFolder.launch(null) },
                        onLaunch = { game ->
                            launchPath(game)?.let {
                                gameLanguage = AppSettings(this).language.forGame(GameLanguages.chosen(this, game.titleId))
                                running = it
                            }
                        },
                    )
                }
            }
        }
    }

    private fun selectLanguage(language: AppLanguage) {
        AppSettings(this).language = language
        if (resources.configuration.locales[0].language != language.tag) recreate()
    }

    /**
     * The dump path of [game] for the core, or null after asking for what is missing: the core
     * reads dumps by path, which needs the all-files access grant.
     */
    private fun launchPath(game: Game): String? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && !Environment.isExternalStorageManager()) {
            Toast.makeText(this, R.string.all_files_needed, Toast.LENGTH_LONG).show()
            startActivity(
                Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")),
            )
            return null
        }
        val path = dumpPath(game.uri) ?: run {
            Toast.makeText(this, R.string.game_path_error, Toast.LENGTH_LONG).show()
            return null
        }
        // The game's DLC from the library scan; the core logs each package it takes or leaves out
        NativeCore.setDlcPaths(game.dlc.mapNotNull { dumpPath(it.uri) }.joinToString("\n"))
        // The enhancements switched on in the settings
        dev.frey.emu.settings.Enhancements.send(this)
        return path
    }
}
