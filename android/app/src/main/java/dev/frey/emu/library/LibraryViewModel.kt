// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import android.app.Application
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** Library state for the UI; scans run on one background thread and can be cancelled. */
class LibraryViewModel(application: Application) : AndroidViewModel(application) {
    val repository = LibraryRepository(application)

    var games by mutableStateOf<List<Game>>(emptyList())
        private set
    var busy by mutableStateOf(false)
        private set
    var status by mutableStateOf("")
        private set
    var warnings by mutableStateOf<List<String>>(emptyList())
        private set

    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private var cancel = AtomicBoolean(false)
    private var cleared = false

    init {
        val root = repository.root
        worker.execute {
            val cached = repository.load()
            main.post {
                if (!cleared && !busy && repository.root == root) games = cached
            }
        }
    }

    fun refresh() {
        if (busy || repository.root.isBlank()) return
        busy = true
        val token = AtomicBoolean(false).also { cancel = it }
        status = "Scanning the folder…"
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
                        status = "Games found: ${it.games.size}"
                    }
                    .onFailure {
                        status = if (it is CancellationException || token.get()) {
                            "Scan cancelled"
                        } else {
                            "Could not refresh: ${it.message}"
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
