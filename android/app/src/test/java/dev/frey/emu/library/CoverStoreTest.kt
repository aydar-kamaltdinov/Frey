// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CoverStoreTest {
    @Test
    fun theMalformedImageRedirectIsFollowedOverHttps() {
        // XboxUnity's answer for Fight Night Round 3 (454107DE), cover 194, 2026-12-07
        assertEquals(
            "https://assets.xboxunity.net/web/Covers/454107DE/194/Cover.jpg",
            CoverStore.coverRedirect("http:/assets.xboxunity.net/web/Covers/454107DE/194/Cover.jpg"),
        )
        assertEquals(
            "https://assets.xboxunity.net/a.jpg",
            CoverStore.coverRedirect("http://assets.xboxunity.net/a.jpg"),
        )
        assertEquals("https://xboxunity.net/a.jpg", CoverStore.coverRedirect("https://xboxunity.net/a.jpg"))
    }

    @Test
    fun redirectsAwayFromXboxUnityAreRefused() {
        assertNull(CoverStore.coverRedirect(null))
        assertNull(CoverStore.coverRedirect("/web/Covers/1/2/Cover.jpg"))
        assertNull(CoverStore.coverRedirect("https://example.com/xboxunity.net/a.jpg"))
        assertNull(CoverStore.coverRedirect("https://evilxboxunity.net/a.jpg"))
        assertNull(CoverStore.coverRedirect("ftp://assets.xboxunity.net/a.jpg"))
    }
}
