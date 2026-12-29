// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.lifecycle.Lifecycle
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** Main-thread callbacks can outlive the UI that created them. Even the same native
 * address belongs to a different session after close and reopen. */
internal class UiSession(val handle: Long) {
    fun recordFrames(current: () -> UiSession?, record: (Long) -> Unit): () -> Unit = {
        if (current() === this) record(handle)
    }

    fun answerSignin(current: () -> UiSession?, answer: (Long, String?) -> Unit): (String?) -> Unit = { name ->
        if (current() === this) answer(handle, name)
    }
}

/** The UI borrows one native handle. The emulation thread owns it until close returns. */
internal class EmulationSessions(private val ui: CoroutineDispatcher) {
    private val ownership = Mutex()

    suspend fun run(
        open: suspend () -> Long?,
        publish: (Long) -> Unit,
        close: (Long) -> Unit,
        play: suspend (Long) -> Unit,
    ) = ownership.withLock {
        val handle = open() ?: return@withLock
        try {
            withContext(ui) { publish(handle) }
            play(handle)
        } finally {
            // Returning from the UI dispatcher checks the receiving context for cancellation.
            withContext(NonCancellable) {
                try {
                    withContext(ui) { publish(0L) }
                } finally {
                    close(handle)
                }
            }
        }
    }
}

/** Wait without polling on the emulation dispatcher. Cancellation leaves the
 * surrounding session responsible for closing its handle exactly once. */
internal suspend fun StateFlow<Lifecycle.State>.awaitVisible(pause: () -> Unit = {}) {
    if (value.isAtLeast(Lifecycle.State.STARTED)) return
    pause()
    first { it.isAtLeast(Lifecycle.State.STARTED) }
}
