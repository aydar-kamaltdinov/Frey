// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import java.io.ByteArrayInputStream
import java.io.DataInputStream

/**
 * Reader of the record `NativeCore.readMetadata` returns. Mirrors `core/crates/jni/src/record.rs`:
 * change both together.
 */
sealed interface MetadataRecord {
    data class Found(
        val titleId: Int,
        val mediaId: Int,
        val disc: Int,
        val discs: Int,
        val title: String,
        val nameSource: NameSource,
        val format: String,
        val icon: ByteArray,
        val note: String,
    ) : MetadataRecord

    /** A title update, save or other package that is neither a game nor DLC */
    data object NotAGame : MetadataRecord

    /** A DLC package of the game [titleId], named [name] */
    data class Dlc(val titleId: Int, val name: String) : MetadataRecord

    data class Failed(val message: String) : MetadataRecord

    companion object {
        private const val STATUS_GAME = 0
        private const val STATUS_NOT_A_GAME = 1
        private const val STATUS_ERROR = 2
        private const val STATUS_DLC = 3
        private const val MAX_TEXT = 64 * 1024
        private const val MAX_ICON = 4 * 1024 * 1024

        fun parse(bytes: ByteArray): MetadataRecord {
            val input = DataInputStream(ByteArrayInputStream(bytes))
            fun field(limit: Int): ByteArray {
                val length = input.readInt()
                require(length in 0..limit) { "Invalid metadata field length $length" }
                return ByteArray(length).also { input.readFully(it) }
            }
            fun text(): String = String(field(MAX_TEXT), Charsets.UTF_8)

            return when (val status = input.readUnsignedByte()) {
                STATUS_GAME -> Found(
                    titleId = input.readInt(),
                    mediaId = input.readInt(),
                    disc = input.readUnsignedByte(),
                    discs = input.readUnsignedByte(),
                    title = text(),
                    nameSource = NameSource.entries[input.readUnsignedByte()],
                    format = text(),
                    icon = field(MAX_ICON),
                    note = text(),
                )
                STATUS_NOT_A_GAME -> NotAGame
                STATUS_ERROR -> Failed(text())
                STATUS_DLC -> Dlc(titleId = input.readInt(), name = text())
                else -> Failed("Unknown metadata status $status")
            }
        }
    }
}
