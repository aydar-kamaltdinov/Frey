// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.DocumentsContract
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewTreeObserver
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.focusable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.displayCutoutPadding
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
import androidx.compose.runtime.produceState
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
import androidx.compose.ui.layout.layout
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleStartEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import dev.frey.emu.BuildConfig
import dev.frey.emu.R
import dev.frey.emu.core.ControllerState
import dev.frey.emu.core.NativeCore
import dev.frey.emu.settings.Profiles
import dev.frey.emu.settings.DisplayMode
import dev.frey.emu.settings.DisplayModeRow
import dev.frey.emu.settings.MonitoringMode
import dev.frey.emu.settings.MonitoringRow
import dev.frey.emu.settings.SCANOUT_WIDTH
import dev.frey.emu.settings.SCANOUT_HEIGHT
import dev.frey.emu.settings.AppSettings
import dev.frey.emu.LaunchOptions
import dev.frey.emu.settings.Drivers
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/** Real time per NativeCore.runSession: leaving the screen waits at most this long. */
private const val RUN_MILLIS = 250L

/** Runs between refreshes of the on-screen report overlay when visible (~1 s). */
private const val REPORT_OVERLAY_RUNS = 4

/** Runs between background checkpoints of report.txt to disk when the overlay is hidden (~30 s). */
private const val REPORT_SAVE_RUNS = 120

/** How long the FPS counter averages over. */
private const val FPS_WINDOW_NANOS = 500_000_000L
private const val TEMPERATURE_INTERVAL_MS = 2_000L

/** Translucency of what lies over the game frame. */
private const val OVERLAY_ALPHA = 0.6f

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
fun RunScreen(path: String, gameLanguage: Int, onBack: () -> Unit) {
    val context = LocalContext.current
    var surface by remember { mutableStateOf<Surface?>(null) }
    var session by remember { mutableStateOf<UiSession?>(null) }
    var report by remember { mutableStateOf("") }
    var failed by remember { mutableStateOf(false) }
    // Frames the game presented per second of real time, over FPS_WINDOW_NANOS
    var fps by remember { mutableStateOf<Float?>(null) }
    var presented by remember { mutableStateOf(false) }
    val settings = remember { AppSettings(context.applicationContext) }
    var displayMode by remember { mutableStateOf(settings.displayMode) }
    var monitoring by remember { mutableStateOf(settings.monitoring) }
    var showLog by remember { mutableStateOf(settings.showReport) }
    val showLogAtomic = remember { java.util.concurrent.atomic.AtomicBoolean(settings.showReport) }
    val controller = remember { ControllerState { session?.handle } }
    var showTouchControls by remember { mutableStateOf(!GamepadInput.hasGamepad()) }
    val focus = remember { FocusRequester() }
    val view = LocalView.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val visibility = lifecycle.currentStateFlow
    // The sign-in prompt the game waits on (0: none)
    var signinPrompt by remember { mutableStateOf(0L) }
    // The game starts once a profile exists (asked for first when there is none)
    var profileReady by remember { mutableStateOf(Profiles.name(context) != null) }

    fun releaseInput() {
        controller.clear()
    }
    LifecycleStartEffect(lifecycle) {
        onStopOrDispose {
            releaseInput()
            fps = null
        }
    }
    DisposableEffect(view) {
        val focusListener = ViewTreeObserver.OnWindowFocusChangeListener { focused ->
            if (!focused) releaseInput()
        }
        val tree = view.viewTreeObserver
        tree.addOnWindowFocusChangeListener(focusListener)
        view.setOnGenericMotionListener { _, event ->
            controller.motion { GamepadInput.applyMotion(event, controller) }
        }
        onDispose {
            if (tree.isAlive) tree.removeOnWindowFocusChangeListener(focusListener)
            view.setOnGenericMotionListener(null)
        }
    }
    LaunchedEffect(Unit) { focus.requestFocus() }

    LaunchedEffect(path, profileReady, lifecycle) {
        if (!profileReady) return@LaunchedEffect
        withContext(emulation) {
            suspend fun open(): Long? = try {
                visibility.awaitVisible()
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
                NativeCore.setGameLanguage(gameLanguage)
                NativeCore.setSynchronousJit(settings.synchronousJit)
                NativeCore.openSession(path)
            } catch (error: Exception) {
                withContext(Dispatchers.Main) {
                    report = context.getString(R.string.run_load_error, error.message.orEmpty()).trimEnd()
                    failed = true
                }
                null
            }
            val reportFile = File(context.getExternalFilesDir(null), REPORT_FILE)
            val reportHeader = "Frey ${BuildConfig.VERSION_NAME} (${BuildConfig.GIT_COMMIT}), " +
                "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}\n"
            fun sessionReport(handle: Long) = reportHeader + NativeCore.sessionReport(handle)
            var lastCheckpoint: Future<*>? = null
            // A stopped title displays the same final report that close writes to disk.
            var finalText: String? = null
            fun finalReport(handle: Long): String {
                finalText?.let { return it }
                if (!NativeCore.flushSessionSaves(handle)) {
                    val app = context.applicationContext
                    app.mainExecutor.execute {
                        Toast.makeText(app, R.string.run_save_error, Toast.LENGTH_LONG).show()
                    }
                }
                return sessionReport(handle).also { finalText = it }
            }
            sessions.run(
                open = ::open,
                publish = { handle ->
                    session = if (handle != 0L) UiSession(handle) else null
                    if (handle != 0L) controller.publish()
                    signinPrompt = 0L
                },
                close = { handle ->
                    try {
                        val text = runCatching { finalReport(handle) }.getOrNull()
                        NativeCore.setSurface(handle, null)
                        // The report worker drains queued checkpoints after shutdown.
                        // Wait on the emulation thread so none can overwrite the final report.
                        runCatching {
                            lastCheckpoint?.get()
                            if (text != null) reportFile.writeText(text)
                        }
                    } finally {
                        NativeCore.closeSession(handle)
                    }
                },
            ) { handle ->
                var runs = 0
                val reportWriter = Executors.newSingleThreadExecutor { Thread(it, "frey-report-io") }
                try {
                    while (coroutineContext.isActive) {
                        visibility.awaitVisible { NativeCore.pauseSession(handle) }
                        val running = NativeCore.runSession(handle, RUN_MILLIS)
                        runs++
                        val overlayVisible = showLogAtomic.get()
                        val needOverlay = overlayVisible && runs % REPORT_OVERLAY_RUNS == 0
                        val needCheckpoint = runs % REPORT_SAVE_RUNS == 0
                        if (running && !needOverlay && !needCheckpoint) continue
                        val text = if (running) sessionReport(handle) else finalReport(handle)
                        if (!running) {
                            withContext(Dispatchers.Main) {
                                report = text
                                failed = true
                            }
                            break
                        }
                        if (needCheckpoint) {
                            lastCheckpoint = reportWriter.submit { runCatching { reportFile.writeText(text) } }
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
        session?.let { NativeCore.setSurface(it.handle, surface) }
    }

    // Read the frame count once per display frame while the game runs.
    LaunchedEffect(session, lifecycle) {
        val owner = session ?: return@LaunchedEffect
        val handle = owner.handle
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            if (session !== owner) return@repeatOnLifecycle
            var windowStart = System.nanoTime()
            var windowFrames = NativeCore.framesPresented(handle)
            // The main thread clears the UI reference before the native handle is closed.
            while (isActive && session === owner) {
                withFrameNanos { }
                if (session !== owner) break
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
    }

    // Full screen while running: the system bars come back with a swipe from the edge
    // Back and the corner button open the game settings: the FPS counter, on-screen controls,
    // the report over the frame, closing the game
    var showMenu by remember { mutableStateOf(false) }
    BackHandler { showMenu = true }
    if (showMenu) {
        RunMenu(
            displayMode = displayMode,
            onDisplayMode = {
                displayMode = it
                settings.displayMode = it
            },
            monitoring = monitoring,
            onMonitoring = {
                monitoring = it
                settings.monitoring = it
            },
            touchControls = showTouchControls,
            onTouchControls = { showTouchControls = it },
            log = showLog,
            onLog = {
                showLog = it
                showLogAtomic.set(it)
            },
            onRecordFrames = session?.recordFrames({ session }) { handle ->
                NativeCore.recordFrames(handle, settings.recordedFrames)
                showMenu = false
                focus.requestFocus()
                Toast.makeText(
                    context,
                    context.getString(
                        R.string.run_recording,
                        settings.recordedFrames,
                        "Android/data/${context.packageName}/files/$RECORDINGS_FOLDER",
                    ),
                    Toast.LENGTH_LONG,
                ).show()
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

    val promptSession = session
    if (signinPrompt != 0L && promptSession != null) {
        val id = signinPrompt
        val answer = promptSession.answerSignin({ session }) { handle, name ->
            if (signinPrompt != id) return@answerSignin
            NativeCore.answerSignin(handle, id, name)
            signinPrompt = 0L
            // The game takes the controller again
            focus.requestFocus()
        }
        SigninDialog(id, answer)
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
            // Center the surface independently of the controls. Crop can extend past the window.
            AndroidView(
                modifier = Modifier.layout { measurable, constraints ->
                    val width = constraints.maxWidth
                    val height = constraints.maxHeight
                    val frame = displayMode.frameSize(width, height)
                    val view = measurable.measure(Constraints.fixed(frame.width, frame.height))
                    layout(width, height) {
                        view.place((width - frame.width) / 2, (height - frame.height) / 2)
                    }
                },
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
                                session?.let { NativeCore.setSurface(it.handle, null) }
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
                TouchControls(controller, Modifier.align(Alignment.BottomCenter).displayCutoutPadding())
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
        if (monitoring != MonitoringMode.OFF) fps?.let { value ->
            PerformanceOverlay(value, monitoring, Modifier.align(Alignment.TopStart).displayCutoutPadding())
        }
        // Small and translucent in the corner, so the frame stays unobstructed
        IconButton(
            onClick = { showMenu = true },
            modifier = Modifier
                .align(Alignment.TopEnd)
                .displayCutoutPadding()
                .padding(8.dp)
                .clip(RoundedCornerShape(50))
                .background(Color.Black.copy(alpha = OVERLAY_ALPHA)),
        ) {
            Icon(Icons.Filled.MoreVert, contentDescription = stringResource(R.string.run_settings), tint = Color.White)
        }
    }
}

/** The game settings: opened by the back button and by the button in the corner. */
@Composable
private fun RunMenu(
    displayMode: DisplayMode,
    onDisplayMode: (DisplayMode) -> Unit,
    monitoring: MonitoringMode,
    onMonitoring: (MonitoringMode) -> Unit,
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
        title = { Text(stringResource(R.string.run_settings)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                DisplayModeRow(displayMode, onDisplayMode)
                MonitoringRow(monitoring, onMonitoring)
                MenuSwitch(stringResource(R.string.run_controls), touchControls, onTouchControls)
                MenuSwitch(stringResource(R.string.run_report), log, onLog)
                // The scene as it is now, replayed on the Mac (frey-replay): for picture bugs
                if (onRecordFrames != null) {
                    TextButton(onClick = onRecordFrames) { Text(stringResource(R.string.run_record)) }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.run_resume)) } },
        dismissButton = { TextButton(onClick = onClose) { Text(stringResource(R.string.run_close)) } },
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

@Composable
private fun PerformanceOverlay(fps: Float, mode: MonitoringMode, modifier: Modifier) {
    val counter = "FPS %.1f".format(fps)
    val label = if (mode == MonitoringMode.ADVANCED) {
        val context = LocalContext.current.applicationContext
        val visibility = LocalLifecycleOwner.current.lifecycle.currentStateFlow
        val temperatures by produceState(Temperatures(null, null), context, visibility) {
            val sensors = withContext(Dispatchers.IO) { ThermalSensors() }
            while (isActive) {
                visibility.awaitVisible()
                value = withContext(Dispatchers.IO) { sensors.read(batteryTemperature(context)) }
                delay(TEMPERATURE_INTERVAL_MS)
            }
        }
        "$counter  ${temperatures.label()}"
    } else {
        counter
    }
    Text(
        text = label,
        color = Color.White,
        fontFamily = FontFamily.Monospace,
        fontSize = 10.sp,
        lineHeight = 12.sp,
        maxLines = 1,
        modifier = modifier
            .padding(4.dp)
            .clip(RoundedCornerShape(4.dp))
            .background(Color.Black.copy(alpha = OVERLAY_ALPHA))
            .padding(horizontal = 5.dp, vertical = 2.dp),
    )
}
