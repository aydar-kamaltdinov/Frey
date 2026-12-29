// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import dev.frey.emu.R
import dev.frey.emu.core.NativeCore
import java.util.concurrent.CancellationException

/**
 * Walks the games directory chosen through SAF and lists what may be a game, without reading
 * file contents (that is the core's job, see [LibraryRepository]):
 * - a directory holding `default.xex` is an extracted game — its subdirectories are its content;
 * - an `.iso` file is a disc image and a `.zar` file is a ZArchive disc;
 * - any other file may be a CON/LIVE/PIRS package (Games on Demand header, XBLA, DLC); the core
 *   tells games and DLC from updates and saves. DLC goes with its game by title id, wherever it
 *   lies in the directory (but not inside an extracted game's folder, which is not walked).
 *
 * `<header>.data` directories (GOD data files) and hidden entries are skipped.
 */
class GameScanner(private val resolver: ContentResolver) {

    data class Candidate(
        val document: Uri,
        val kind: Int,
        /** Shown when the metadata has no title */
        val fallbackName: String,
    )

    private data class Child(val id: String, val name: String, val directory: Boolean)

    companion object {
        const val EXECUTABLE = "default.xex"
        private const val DISC_IMAGE_SUFFIX = ".iso"
        private const val ZARCHIVE_SUFFIX = ".zar"
        private const val DATA_DIRECTORY_SUFFIX = ".data"
        private const val MAX_DEPTH = 12
        private const val MAX_ENTRIES = 20_000

        /** SAF names the file here. The core receives only its descriptor and kind. */
        internal fun classifyFile(name: String, folder: String): Pair<Int, String> {
            val kind = when {
                name.endsWith(DISC_IMAGE_SUFFIX, true) -> NativeCore.KIND_DISC_IMAGE
                name.endsWith(ZARCHIVE_SUFFIX, true) -> NativeCore.KIND_ZARCHIVE
                else -> return NativeCore.KIND_PACKAGE to folder
            }
            return kind to name.substringBeforeLast('.')
        }
    }

    fun scan(tree: Uri, cancelled: () -> Boolean, progress: (String) -> Unit): List<Candidate> {
        val candidates = mutableListOf<Candidate>()
        var seen = 0

        fun walk(directoryId: String, name: String, depth: Int) {
            if (cancelled()) throw CancellationException()
            if (depth > MAX_DEPTH) throw ScanFailure(ScanMessage(R.string.detail_depth, MAX_DEPTH))
            progress(name)
            val children = children(tree, directoryId)
            seen += children.size
            if (seen > MAX_ENTRIES) throw ScanFailure(ScanMessage(R.string.detail_many))

            val executable = children.firstOrNull { !it.directory && it.name.equals(EXECUTABLE, true) }
            if (executable != null) {
                candidates += Candidate(document(tree, executable.id), NativeCore.KIND_EXECUTABLE, name)
                return
            }
            for (child in children) {
                when {
                    child.name.startsWith('.') -> Unit
                    child.directory && child.name.endsWith(DATA_DIRECTORY_SUFFIX, true) -> Unit
                    child.directory -> walk(child.id, child.name, depth + 1)
                    else -> {
                        val (kind, fallback) = classifyFile(child.name, name)
                        candidates += Candidate(document(tree, child.id), kind, fallback)
                    }
                }
            }
        }

        walk(DocumentsContract.getTreeDocumentId(tree), "", 0)
        return candidates
    }

    private fun document(tree: Uri, id: String): Uri = DocumentsContract.buildDocumentUriUsingTree(tree, id)

    private fun children(tree: Uri, directoryId: String): List<Child> {
        val uri = DocumentsContract.buildChildDocumentsUriUsingTree(tree, directoryId)
        val projection = arrayOf(Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE)
        val cursor = resolver.query(uri, projection, null, null, null)
            ?: throw ScanFailure(ScanMessage(R.string.detail_unreadable, directoryId))
        return cursor.use {
            buildList {
                while (it.moveToNext()) {
                    add(Child(it.getString(0), it.getString(1) ?: "", it.getString(2) == Document.MIME_TYPE_DIR))
                }
            }
        }
    }
}
