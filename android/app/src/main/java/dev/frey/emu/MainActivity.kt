// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu

import android.content.Intent
import dev.frey.emu.core.NativeCore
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

    /** Games directory through SAF; the read grant is kept across restarts. */
    private val chooseFolder = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }.onSuccess {
            library.select(uri.toString())
        }.onFailure {
            Toast.makeText(this, "Could not keep access to the folder", Toast.LENGTH_LONG).show()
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
                is dev.frey.emu.settings.DriverResult.Error -> android.util.Log.w("frey", "driver zip $path: ${result.message}")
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
            Toast.makeText(this, "Access to all files is needed: games are read by path", Toast.LENGTH_LONG).show()
            startActivity(
                Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")),
            )
            return null
        }
        val path = dumpPath(game.uri) ?: run {
            Toast.makeText(this, "Could not find the game's path", Toast.LENGTH_LONG).show()
            return null
        }
        // The game's DLC from the library scan; the core logs each package it takes or leaves out
        NativeCore.setDlcPaths(game.dlc.mapNotNull { dumpPath(it.uri) }.joinToString("\n"))
        // The language chosen for the game in its menu (0: the default, English)
        NativeCore.setGameLanguage(dev.frey.emu.settings.GameLanguages.chosen(this, game.titleId))
        // The enhancements switched on in the settings
        dev.frey.emu.settings.Enhancements.send(this)
        return path
    }
}
