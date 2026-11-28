// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

/** One library entry. Paths point into the app's private files (icons, covers). */
data class Game(
    /** SAF document of the executable, disc image or package header */
    val uri: String,
    val title: String,
    /** Short label: FOLDER, ISO, GOD, XBLA, DEMO, STFS */
    val format: String,
    /** 8 hex digits, empty when unknown */
    val titleId: String,
    val mediaId: String,
    val disc: Int,
    val discs: Int,
    val nameSource: NameSource,
    /** Embedded icon (PNG), empty when the dump has none */
    val icon: String = "",
    /** Front cover from XboxUnity, empty until downloaded */
    val cover: String = "",
    /** Why some metadata is missing */
    val note: String = "",
) {
    /** The picture the card shows: the cover, else the embedded icon. */
    val image: String get() = cover.ifBlank { icon }
}

enum class NameSource {
    PackageHeader,
    TitleResource,
    FileName,
}
