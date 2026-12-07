// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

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
