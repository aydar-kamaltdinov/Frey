// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import java.util.concurrent.Executors
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Test

class EmulationSessionsTest {
    @Test
    fun cancelledSessionReleasesHandleBeforeNextOpen() {
        Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { ui ->
            Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { emulation ->
                runBlocking {
                    val sessions = EmulationSessions(ui)
                    val events = mutableListOf<String>()
                    val playing = CompletableDeferred<Unit>()
                    val nextRequested = CompletableDeferred<Unit>()
                    val ownerThread = withContext(emulation) { Thread.currentThread() }
                    val publish: (Long) -> Unit = { events.add("publish $it") }
                    val close: (Long) -> Unit = {
                        check(Thread.currentThread() === ownerThread)
                        events.add("close $it")
                    }
                    val first = launch(emulation) {
                        sessions.run({ 1L }, publish, close) {
                            playing.complete(Unit)
                            awaitCancellation()
                        }
                    }
                    playing.await()
                    val next = launch(emulation) {
                        nextRequested.complete(Unit)
                        sessions.run(
                            open = {
                                events.add("open 2")
                                2L
                            },
                            publish = publish,
                            close = close,
                        ) {}
                    }
                    nextRequested.await()
                    first.cancelAndJoin()
                    next.join()
                    assertEquals(
                        listOf("publish 1", "publish 0", "close 1", "open 2", "publish 2", "publish 0", "close 2"),
                        events,
                    )
                }
            }
        }
    }
}
