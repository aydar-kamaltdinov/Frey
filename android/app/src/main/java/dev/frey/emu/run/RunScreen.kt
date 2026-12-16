// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import android.app.Activity
import android.net.Uri
import android.os.Environment
import android.provider.DocumentsContract
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.focusable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.onKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import dev.frey.emu.core.ControllerState
import dev.frey.emu.core.NativeCore
import dev.frey.emu.settings.Profiles
import dev.frey.emu.settings.AppSettings
import dev.frey.emu.LaunchOptions
import dev.frey.emu.settings.Drivers
import java.io.File
import java.util.concurrent.Executors
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/** Real time per NativeCore.runSession: leaving the screen waits at most this long. */
private const val RUN_MILLIS = 250L

/** Runs between refreshes of the on-screen report overlay when visible (~1 s). */
private const val REPORT_OVERLAY_RUNS = 4

/** Runs between background checkpoints of report.txt to disk when the overlay is hidden (~30 s). */
private const val REPORT_SAVE_RUNS = 120

/** The console's screen: 1280x720. */
private const val SCREEN_ASPECT_RATIO = 16f / 9f

/** How long the FPS counter averages over. */
private const val FPS_WINDOW_NANOS = 1_000_000_000L

/** Translucency of what lies over the game frame. */
private const val OVERLAY_ALPHA = 0.6f

/** The swapchain buffer size: the Xbox 360's 720p scanout, scaled to the screen by the compositor */
private const val SCANOUT_WIDTH = 1280
private const val SCANOUT_HEIGHT = 720

/** The session's report, in the app's external files directory (reachable by `adb pull`). */
private const val REPORT_FILE = "report.txt"
private const val LOG_FILE = "log.txt"
// Frame recordings of the menu's "Record frames" (frey-replay input)
private const val RECORDINGS_FOLDER = "recordings"
/** The previous run's log and report, kept when a game starts (one run back) */
private const val PREVIOUS_LOG_FILE = "log.prev.txt"
private const val PREVIOUS_REPORT_FILE = "report.prev.txt"

/**
 * Keeps the last run's log and report as `*.prev.txt` before a new run empties them: a hang
 * looked at after starting the game again is still there.
 */
private fun keepPreviousLogs(directory: File?) {
    directory ?: return
    for ((current, previous) in listOf(LOG_FILE to PREVIOUS_LOG_FILE, REPORT_FILE to PREVIOUS_REPORT_FILE)) {
        val file = File(directory, current)
        if (file.isFile) {
            val target = File(directory, previous)
            target.delete()
            file.renameTo(target)
        }
    }
}

/** The one thread that touches sessions. */
private val emulation = Executors.newSingleThreadExecutor { Thread(it, "frey-emulation") }
    .asCoroutineDispatcher()

private val sessions = EmulationSessions(Dispatchers.Main)

/**
 * The file behind a SAF document of the external storage provider: the core reads dumps
 * (folders with their content) through paths, which needs the all-files access grant.
 * For an extracted game the document is its `default.xex`; the dump is its folder.
 */
fun dumpPath(uri: String): String? {
    val id = runCatching { DocumentsContract.getDocumentId(Uri.parse(uri)) }.getOrNull() ?: return null
    val volume = id.substringBefore(':')
    val relative = id.substringAfter(':', "")
    val root = if (volume.equals("primary", ignoreCase = true)) {
        Environment.getExternalStorageDirectory().path
    } else {
        "/storage/$volume"
    }
    val file = File(root, relative)
    return if (file.name.equals("default.xex", ignoreCase = true)) file.parent else file.path
}

/**
 * Runs a game and shows its frames: full screen,
 * a physical controller through key and joystick events, on-screen controls over the frame, a
 * corner button and the back button for the game settings, and the FPS counter.
 * Leaving the screen stops the emulation (the loop checks for cancellation between runs).
 */
@Composable
fun RunScreen(path: String, onBack: () -> Unit) {
    val context = LocalContext.current
    var surface by remember { mutableStateOf<Surface?>(null) }
    var session by remember { mutableStateOf(0L) }
    var report by remember { mutableStateOf("") }
    var failed by remember { mutableStateOf(false) }
    // Frames the game presented per second of real time, over FPS_WINDOW_NANOS
    var fps by remember { mutableStateOf<Float?>(null) }
    var presented by remember { mutableStateOf(false) }
    val settings = remember { AppSettings(context.applicationContext) }
    var showFps by remember { mutableStateOf(settings.showFps) }
    var showLog by remember { mutableStateOf(settings.showReport) }
    val showLogAtomic = remember { java.util.concurrent.atomic.AtomicBoolean(settings.showReport) }
    val controller = remember { ControllerState() }
    var showTouchControls by remember { mutableStateOf(!GamepadInput.hasGamepad()) }
    val focus = remember { FocusRequester() }
    val view = LocalView.current
    // The sign-in prompt the game waits on (0: none)
    var signinPrompt by remember { mutableStateOf(0L) }
    // The game starts once a profile exists (asked for first when there is none)
    var profileReady by remember { mutableStateOf(Profiles.name(context) != null) }

    // Joystick axes arrive as generic motion events on the view
    DisposableEffect(view) {
        view.setOnGenericMotionListener { _, event -> GamepadInput.applyMotion(event, controller) }
        onDispose { view.setOnGenericMotionListener(null) }
    }
    LaunchedEffect(Unit) { focus.requestFocus() }

    LaunchedEffect(path, profileReady) {
        if (!profileReady) return@LaunchedEffect
        withContext(emulation) {
            suspend fun open(): Long? = try {
                // The driver and Turnip flags: this launch's (`LaunchOptions`, scripted runs), else the settings'
                val driverId = LaunchOptions.driver ?: settings.vulkanDriver.orEmpty()
                NativeCore.setTuDebug(LaunchOptions.tuDebug ?: settings.tuDebug)
                NativeCore.setVulkanDriver(Drivers.library(context, driverId)?.absolutePath)
                NativeCore.setPipelineCacheDirectory(
                    java.io.File(context.cacheDir, "pipelines").absolutePath,
                )
                NativeCore.setProfileDirectory(Profiles.directory(context).absolutePath)
                NativeCore.setDirectPresent(true)
                // The menu's "Record frames" writes here (adb pull, then frey-replay on the Mac)
                NativeCore.setRecordingFolder(
                    File(context.getExternalFilesDir(null), RECORDINGS_FOLDER).absolutePath,
                )
                // Next to the report: why a game stopped is in it (the report only names the stop)
                keepPreviousLogs(context.getExternalFilesDir(null))
                NativeCore.setLogFile(File(context.getExternalFilesDir(null), LOG_FILE).absolutePath)
                NativeCore.openSession(path)
            } catch (error: Exception) {
                withContext(Dispatchers.Main) {
                    report = "Failed to load: ${error.message}"
                    failed = true
                }
                null
            }
            val reportFile = File(context.getExternalFilesDir(null), REPORT_FILE)
            sessions.run(
                open = ::open,
                publish = { session = it },
                close = { handle ->
                    try {
                        NativeCore.setSurface(handle, null)
                        runCatching { reportFile.writeText(NativeCore.sessionReport(handle)) }
                    } finally {
                        NativeCore.closeSession(handle)
                    }
                },
            ) { handle ->
                var runs = 0
                val reportWriter = Executors.newSingleThreadExecutor { Thread(it, "frey-report-io") }
                try {
                    while (coroutineContext.isActive) {
                        val running = NativeCore.runSession(handle, RUN_MILLIS)
                        runs++
                        val overlayVisible = showLogAtomic.get()
                        val needOverlay = overlayVisible && runs % REPORT_OVERLAY_RUNS == 0
                        val needCheckpoint = runs % REPORT_SAVE_RUNS == 0
                        if (running && !needOverlay && !needCheckpoint) continue
                        val text = NativeCore.sessionReport(handle)
                        if (!running) {
                            runCatching { reportFile.writeText(text) }
                            withContext(Dispatchers.Main) {
                                report = text
                                failed = true
                            }
                            break
                        }
                        if (needCheckpoint) {
                            reportWriter.execute { runCatching { reportFile.writeText(text) } }
                        }
                        if (needOverlay) {
                            withContext(Dispatchers.Main) { report = text }
                        }
                    }
                } finally {
                    reportWriter.shutdown()
                }
            }
        }
    }

    // Frames go straight from the core into this surface while both exist
    LaunchedEffect(session, surface) {
        if (session != 0L) NativeCore.setSurface(session, surface)
    }

    // Once per display frame while the game runs: input in, the frame count out
    LaunchedEffect(session) {
        val handle = session
        if (handle == 0L) return@LaunchedEffect
        var windowStart = System.nanoTime()
        var windowFrames = NativeCore.framesPresented(handle)
        // `session` turns 0 on this (main) thread before the handle is closed
        while (isActive && session == handle) {
            withFrameNanos { }
            if (session != handle) break
            controller.applyTo(handle)
            signinPrompt = NativeCore.signinPrompt(handle)
            val count = NativeCore.framesPresented(handle)
            if (count > 0) presented = true
            val now = System.nanoTime()
            if (now - windowStart < FPS_WINDOW_NANOS) continue
            fps = (count - windowFrames) / ((now - windowStart) / 1e9f)
            windowStart = now
            windowFrames = count
        }
    }

    // Full screen while running: the system bars come back with a swipe from the edge
    FullScreen()
    // Back and the corner button open the game settings: the FPS counter, on-screen controls,
    // the report over the frame, closing the game
    var showMenu by remember { mutableStateOf(false) }
    BackHandler { showMenu = true }
    if (showMenu) {
        RunMenu(
            fps = showFps,
            onFps = {
                showFps = it
                // The same setting as in the library's settings: kept for the next games
                settings.showFps = it
            },
            touchControls = showTouchControls,
            onTouchControls = { showTouchControls = it },
            log = showLog,
            onLog = {
                showLog = it
                showLogAtomic.set(it)
            },
            onRecordFrames = if (session != 0L) {
                {
                    NativeCore.recordFrames(session, settings.recordedFrames)
                    showMenu = false
                    focus.requestFocus()
                    Toast.makeText(
                        context,
                        "Recording ${settings.recordedFrames} frames into " +
                            "Android/data/${context.packageName}/files/$RECORDINGS_FOLDER",
                        Toast.LENGTH_LONG,
                    ).show()
                }
            } else {
                null
            },
            onClose = {
                showMenu = false
                onBack()
            },
            onDismiss = {
                showMenu = false
                // The game takes the controller again
                focus.requestFocus()
            },
        )
    }

    if (!profileReady) {
        FirstProfileDialog { name ->
            if (name != null && Profiles.create(context, name)) profileReady = true else onBack()
        }
    }

    if (signinPrompt != 0L && session != 0L) {
        val handle = session
        val id = signinPrompt
        SigninDialog(id) { name ->
            NativeCore.answerSignin(handle, id, name)
            signinPrompt = 0L
            // The game takes the controller again
            focus.requestFocus()
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .fillMaxSize()
                .focusRequester(focus)
                .focusable()
                .onKeyEvent { event ->
                    GamepadInput.applyKey(
                        event.nativeKeyEvent.keyCode,
                        event.type == KeyEventType.KeyDown,
                        controller,
                    )
                },
        ) {
            // The game's 16:9 screen, as large as fits
            AndroidView(
                modifier = Modifier.aspectRatio(SCREEN_ASPECT_RATIO),
                factory = { viewContext ->
                    SurfaceView(viewContext).apply {
                        // The console's 1280x720 output size: the display hardware scales the
                        // buffer to the view, so the GPU no longer stretches every frame to
                        // 1920x1080 in its blit
                        holder.setFixedSize(SCANOUT_WIDTH, SCANOUT_HEIGHT)
                        holder.addCallback(object : SurfaceHolder.Callback {
                            override fun surfaceCreated(holder: SurfaceHolder) {
                                surface = holder.surface
                            }

                            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                                surface = holder.surface
                            }

                            override fun surfaceDestroyed(holder: SurfaceHolder) {
                                // The core must stop drawing into it before it goes
                                if (session != 0L) NativeCore.setSurface(session, null)
                                surface = null
                            }
                        })
                    }
                },
            )
            if (!presented && !failed) {
                CircularProgressIndicator()
            }
            // Over the frame, like a handheld's buttons: the frame keeps its full size
            if (showTouchControls) {
                TouchControls(controller, Modifier.align(Alignment.BottomCenter))
            }
        }
        // The log lies over the frame when asked for, and once the run stopped
        if (showLog || failed) {
            Text(
                text = report,
                color = Color.White,
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .heightIn(max = 240.dp)
                    .background(Color.Black.copy(alpha = OVERLAY_ALPHA))
                    .verticalScroll(rememberScrollState())
                    .padding(12.dp),
            )
        }
        fps?.takeIf { showFps }?.let { value ->
            Text(
                text = "FPS %.1f".format(value),
                color = Color.White,
                fontFamily = FontFamily.Monospace,
                style = MaterialTheme.typography.labelMedium,
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(8.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color.Black.copy(alpha = OVERLAY_ALPHA))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        }
        // Small and translucent in the corner, so the frame stays unobstructed
        IconButton(
            onClick = { showMenu = true },
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(8.dp)
                .clip(RoundedCornerShape(50))
                .background(Color.Black.copy(alpha = OVERLAY_ALPHA)),
        ) {
            Icon(Icons.Filled.MoreVert, contentDescription = "Game settings", tint = Color.White)
        }
    }
}

/** The game settings: opened by the back button and by the button in the corner. */
@Composable
private fun RunMenu(
    fps: Boolean,
    onFps: (Boolean) -> Unit,
    touchControls: Boolean,
    onTouchControls: (Boolean) -> Unit,
    log: Boolean,
    onLog: (Boolean) -> Unit,
    onRecordFrames: (() -> Unit)?,
    onClose: () -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Game settings") },
        text = {
            Column {
                MenuSwitch("Show FPS", fps, onFps)
                MenuSwitch("On-screen controls", touchControls, onTouchControls)
                MenuSwitch("Report over the game", log, onLog)
                // The scene as it is now, replayed on the Mac (frey-replay): for picture bugs
                if (onRecordFrames != null) {
                    TextButton(onClick = onRecordFrames) { Text("Record frames") }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Resume") } },
        dismissButton = { TextButton(onClick = onClose) { Text("Close game") } },
    )
}

@Composable
private fun MenuSwitch(title: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onChange(!checked) }
            .padding(vertical = 4.dp),
    ) {
        Text(title, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

/** Hides the status and navigation bars while on screen; a swipe shows them for a moment. */
@Composable
private fun FullScreen() {
    val view = LocalView.current
    DisposableEffect(view) {
        val window = (view.context as? Activity)?.window
        val controller = window?.let { WindowCompat.getInsetsController(it, view) }
        controller?.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller?.hide(WindowInsetsCompat.Type.systemBars())
        onDispose { controller?.show(WindowInsetsCompat.Type.systemBars()) }
    }
}
