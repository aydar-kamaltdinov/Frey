// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.run

import androidx.lifecycle.Lifecycle
import java.util.concurrent.Executors
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Test

class EmulationSessionsTest {
    @Test
    fun recordingCallbackExpiresWhenItsSessionCloses() {
        val owner = UiSession(7L)
        var current: UiSession? = owner
        val recordings = mutableListOf<Long>()
        val record = owner.recordFrames({ current }) { recordings.add(it) }

        record()
        current = null
        record()
        current = UiSession(owner.handle)
        record()
        assertEquals(listOf(7L), recordings)
    }

    @Test
    fun signinCallbackForwardsCancellationOnlyToItsOwnSession() {
        val owner = UiSession(5L)
        var current: UiSession? = owner
        val answers = mutableListOf<Pair<Long, String?>>()
        val answer = owner.answerSignin({ current }) { handle, name -> answers.add(handle to name) }

        answer(null)
        current = null
        answer("Late")
        current = UiSession(owner.handle)
        answer("Reused")
        assertEquals(listOf(5L to null), answers)
    }

    @Test
    fun stoppedActivityKeepsTheSameHandleAndResumesOnlyWhenVisible() = runBlocking {
        val visibility = MutableStateFlow(Lifecycle.State.STARTED)
        val events = mutableListOf<String>()
        val owner = launch(start = CoroutineStart.UNDISPATCHED) {
            EmulationSessions(Dispatchers.Unconfined).run(
                open = { 5L },
                publish = {},
                close = { events.add("close $it") },
            ) { handle ->
                visibility.awaitVisible { error("visible") }
                events.add("run $handle")
                visibility.value = Lifecycle.State.CREATED
                visibility.awaitVisible { events.add("pause $handle") }
                events.add("run $handle")
            }
        }
        assertEquals(listOf("run 5", "pause 5"), events)
        visibility.value = Lifecycle.State.STARTED
        owner.join()
        assertEquals(listOf("run 5", "pause 5", "run 5", "close 5"), events)
    }

    @Test
    fun leavingWhileStoppedClosesWithoutResuming() = runBlocking {
        val visibility = MutableStateFlow(Lifecycle.State.CREATED)
        val events = mutableListOf<String>()
        val owner = launch(start = CoroutineStart.UNDISPATCHED) {
            EmulationSessions(Dispatchers.Unconfined).run(
                open = { 7L },
                publish = {},
                close = { events.add("close $it") },
            ) { handle ->
                visibility.awaitVisible { events.add("pause $handle") }
                error("cancelled session resumed")
            }
        }
        owner.cancelAndJoin()
        assertEquals(listOf("pause 7", "close 7"), events)
    }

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
