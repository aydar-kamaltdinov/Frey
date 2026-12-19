// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import android.app.Application
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import dev.frey.emu.R
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** Library state for the UI; scans run on one background thread and can be cancelled. */
class LibraryViewModel(application: Application) : AndroidViewModel(application) {
    val repository = LibraryRepository(application)

    /** Null only while restoring the index. An empty list can show folder setup. */
    var games by mutableStateOf<List<Game>?>(null)
        private set
    var busy by mutableStateOf(false)
        private set
    var status by mutableStateOf<ScanMessage?>(null)
        private set
    var warnings by mutableStateOf<List<ScanMessage>>(emptyList())
        private set

    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var cancel = AtomicBoolean(false)
    private var cleared = false

    init {
        if (repository.root.isBlank()) {
            games = emptyList()
        } else {
            worker.execute {
                val cached = repository.load()
                main.post {
                    // Selecting another folder supersedes the pending index.
                    if (!cleared && games == null) games = cached
                }
            }
        }
    }

    fun refresh() {
        if (busy || repository.root.isBlank()) return
        busy = true
        val token = AtomicBoolean(false).also { cancel = it }
        status = ScanMessage(R.string.detail_scanning)
        warnings = emptyList()
        worker.execute {
            val result = runCatching {
                repository.scan({ token.get() }) { message ->
                    main.post { if (!cleared && !token.get()) status = message }
                }
            }
            main.post {
                if (cleared) return@post
                busy = false
                result
                    .onSuccess {
                        games = it.games
                        warnings = it.warnings
                        status = ScanMessage(R.string.detail_found, it.games.size)
                    }
                    .onFailure {
                        status = when {
                            it is CancellationException || token.get() -> ScanMessage(R.string.detail_cancelled)
                            it is ScanFailure -> it.reason
                            else -> ScanMessage(R.string.detail_refresh_failed)
                        }
                    }
            }
        }
    }

    fun select(root: String) {
        if (busy) return
        repository.root = root
        games = emptyList()
        refresh()
    }

    fun cancel() {
        cancel.set(true)
    }

    override fun onCleared() {
        cleared = true
        cancel()
        worker.shutdown()
        super.onCleared()
    }
}
