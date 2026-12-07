// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.AtomicFile
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.URL
import java.util.Locale
import java.util.concurrent.CancellationException
import javax.net.ssl.HttpsURLConnection

/**
 * Front covers from XboxUnity, cached by Title ID (decision F5).
 *
 * Only the public Title ID leaves the device. XboxUnity serves unfolded DVD jackets; the front
 * panel is the right-hand part, 0.708 × height wide. Covers belong to their owners and are never
 * shipped with the app.
 */
class CoverStore(
    private val directory: File,
    private val fetch: (url: String, limit: Int, cancelled: () -> Boolean) -> ByteArray = ::download,
) {
    companion object {
        private const val COVER_INFO = "https://xboxunity.net/Resources/Lib/CoverInfo.php?titleid="
        private const val COVER_IMAGE = "https://xboxunity.net/Resources/Lib/Cover.php?size=large&cid="
        private const val INFO_LIMIT = 256 * 1024
        private const val IMAGE_LIMIT = 8 * 1024 * 1024
        private const val MAX_COVERS_IN_RESPONSE = 1000
        /** Listed covers tried in rank order when an image is empty or unusable */
        private const val MAX_COVER_TRIES = 5
        private const val MIN_SIDE = 300
        private const val MAX_SIDE = 4096
        private const val MAX_PIXELS = 8_000_000L
        /** Unfolded jacket aspect range, and the front panel's width relative to height */
        private const val JACKET_MIN_ASPECT = 1.35f
        private const val JACKET_MAX_ASPECT = 1.65f
        private const val FRONT_PANEL_ASPECT = 0.708f
        private const val JPEG_QUALITY = 95
        private const val CONNECT_TIMEOUT_MS = 4000
        private const val READ_TIMEOUT_MS = 4000
        private const val DOWNLOAD_DEADLINE_MS = 12_000L
        private const val BUFFER_SIZE = 16 * 1024
        /** Host of the covers and of the address their images are moved to */
        private const val COVER_HOST = "xboxunity.net"
        /** Redirects followed for one download (the image address answers with one) */
        private const val MAX_REDIRECTS = 1
        private val REDIRECTS = setOf(301, 302, 303, 307, 308)
        private val TITLE_ID = Regex("[0-9A-Fa-f]{8}")
        private val COVER_ID = Regex("[0-9]{1,12}")

        /**
         * Where a redirect of XboxUnity's leads, over HTTPS, or null when it leaves XboxUnity.
         * Since 2026 Cover.php answers 301 with a Location missing a slash
         * ("http:/assets.xboxunity.net/web/Covers/<title>/<cover>/Cover.jpg"); the image is
         * served at that address over HTTPS too. Without following it no new cover downloaded.
         */
        internal fun coverRedirect(location: String?): String? {
            val address = location?.trim() ?: return null
            val rest = Regex("^https?:/+(.*)$", RegexOption.IGNORE_CASE).find(address)?.groupValues?.get(1)
                ?: return null
            val host = rest.substringBefore('/').substringBefore('?').lowercase(Locale.ROOT)
            val ours = host == COVER_HOST || host.endsWith(".$COVER_HOST")
            return if (ours) "https://$rest" else null
        }

        private fun download(url: String, limit: Int, cancelled: () -> Boolean): ByteArray =
            download(url, limit, cancelled, MAX_REDIRECTS)

        private fun download(url: String, limit: Int, cancelled: () -> Boolean, redirects: Int): ByteArray {
            if (cancelled()) throw CancellationException()
            val connection = URL(url).openConnection() as HttpsURLConnection
            connection.connectTimeout = CONNECT_TIMEOUT_MS
            connection.readTimeout = READ_TIMEOUT_MS
            connection.instanceFollowRedirects = false
            val deadline = SystemClock.elapsedRealtime() + DOWNLOAD_DEADLINE_MS
            try {
                if (connection.responseCode in REDIRECTS && redirects > 0) {
                    val location = connection.getHeaderField("Location")
                    val next = checkNotNull(coverRedirect(location)) { "redirect outside $COVER_HOST: $location" }
                    return download(next, limit, cancelled, redirects - 1)
                }
                check(connection.responseCode == 200) { "HTTP ${connection.responseCode}" }
                check(connection.contentLengthLong <= limit) { "Response exceeds the size limit" }
                return connection.inputStream.use { input ->
                    val output = ByteArrayOutputStream()
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        if (cancelled()) throw CancellationException()
                        check(SystemClock.elapsedRealtime() <= deadline) { "Download timed out" }
                        val count = input.read(buffer)
                        if (count < 0) break
                        check(output.size() + count <= limit) { "Response exceeds the size limit" }
                        output.write(buffer, 0, count)
                    }
                    output.toByteArray()
                }
            } finally {
                connection.disconnect()
            }
        }

        private fun acceptable(bytes: ByteArray): Boolean {
            if (bytes.size > IMAGE_LIMIT) return false
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
            return bounds.outWidth in MIN_SIDE..MAX_SIDE &&
                bounds.outHeight in MIN_SIDE..MAX_SIDE &&
                bounds.outWidth.toLong() * bounds.outHeight <= MAX_PIXELS
        }
    }

    init {
        directory.mkdirs()
    }

    /** The cached or downloaded cover of [titleId]; null when there is none (warning explains). */
    fun cover(titleId: String, cancelled: () -> Boolean, warning: (String) -> Unit): File? {
        if (!titleId.matches(TITLE_ID) || titleId == "00000000") return null
        val target = AtomicFile(File(directory, "${titleId.uppercase(Locale.ROOT)}.jpg"))
        val cached = runCatching { target.openRead().use { acceptable(it.readBytes()) } }.getOrDefault(false)
        if (cached) return target.baseFile
        return try {
            download(titleId, target, cancelled)
            target.baseFile
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            warning("cover unavailable (${e.message})")
            null
        }
    }

    /**
     * The image of the best-ranked cover that downloads as a usable picture. The server can list
     * a cover whose image is empty (DOOM 3 BFG 425307F1: cover 26918 answers 200 with no bytes),
     * so the next ones are tried, up to [MAX_COVER_TRIES]; the error names every failed cover.
     */
    private fun firstAcceptableImage(ranked: List<JSONObject>, cancelled: () -> Boolean): ByteArray {
        val failures = mutableListOf<String>()
        for (row in ranked.take(MAX_COVER_TRIES)) {
            val id = row.optString("CoverID")
            if (!id.matches(COVER_ID)) {
                failures += "invalid id"
                continue
            }
            val bytes = try {
                fetch(COVER_IMAGE + id, IMAGE_LIMIT, cancelled)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                failures += "$id: ${e.message}"
                continue
            }
            if (acceptable(bytes)) return bytes
            failures += "$id: unsupported image (${bytes.size} bytes)"
        }
        error("no usable cover image (${failures.joinToString("; ")})")
    }

    private fun download(titleId: String, target: AtomicFile, cancelled: () -> Boolean) {
        val info = JSONObject(String(fetch(COVER_INFO + titleId, INFO_LIMIT, cancelled), Charsets.UTF_8))
        val rows = info.getJSONArray("Covers")
        check(rows.length() <= MAX_COVERS_IN_RESPONSE) { "Too many covers in the response" }
        val ranked = (0 until rows.length())
            .map { rows.getJSONObject(it) }
            .sortedWith(
                compareByDescending<JSONObject> { it.optString("Official") == "1" }
                    .thenByDescending { it.optString("Rating").toDoubleOrNull() ?: 0.0 },
            )
        check(ranked.isNotEmpty()) { "no cover listed" }
        val bytes = firstAcceptableImage(ranked, cancelled)
        val bitmap = requireNotNull(BitmapFactory.decodeByteArray(bytes, 0, bytes.size)) { "Undecodable cover" }
        try {
            val aspect = bitmap.width.toFloat() / bitmap.height
            val front = if (aspect in JACKET_MIN_ASPECT..JACKET_MAX_ASPECT) {
                val width = (bitmap.height * FRONT_PANEL_ASPECT).toInt()
                Bitmap.createBitmap(bitmap, bitmap.width - width, 0, width, bitmap.height)
            } else {
                bitmap
            }
            try {
                if (cancelled()) throw CancellationException()
                val output = target.startWrite()
                try {
                    check(front.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, output))
                    target.finishWrite(output)
                } catch (e: Exception) {
                    target.failWrite(output)
                    throw e
                }
            } finally {
                if (front !== bitmap) front.recycle()
            }
        } finally {
            bitmap.recycle()
        }
    }
}
