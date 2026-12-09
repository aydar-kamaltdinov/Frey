// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.util.zip.ZipInputStream

/** A Vulkan driver installed from a zip (a Turnip build): its folder, name and library. Kept
 * in the app's files (`files/drivers/<id>/`: `meta.json` and the library). */
data class Driver(val id: String, val name: String, val version: String, val library: File)

sealed interface DriverResult {
    data class Ok(val driver: Driver) : DriverResult
    data class Error(val message: String) : DriverResult
}

/**
 * Vulkan drivers the core can use in place of the system's. A driver zip holds `meta.json`
 * (`name`, `driverVersion`, `libraryName`) and that library; installing extracts both into a
 * folder of its own in app storage, where the core loads the library from.
 */
object Drivers {
    private const val META = "meta.json"
    private const val DEFAULT_ID = "driver"
    private val ID_UNSAFE = Regex("[^A-Za-z0-9._-]+")
    /** Bounds of an archive: a driver zip holds a few files of tens of MiB */
    private const val MAX_ENTRIES = 4096
    private const val MAX_UNPACKED_BYTES = 512L shl 20
    private const val COPY_BUFFER_BYTES = 64 * 1024

    private fun root(context: Context): File = File(context.filesDir, "drivers")

    /** The installed drivers, by name. */
    fun installed(context: Context): List<Driver> = installedIn(root(context))

    /** The library of the installed driver [id]; null for the system driver or a missing one. */
    fun library(context: Context, id: String): File? = libraryIn(root(context), id)

    fun installZip(context: Context, uri: Uri): DriverResult {
        val input = context.contentResolver.openInputStream(uri)
            ?: return DriverResult.Error("Could not read the file")
        return installToRoot(root(context), File(context.filesDir, "drivers.tmp"), input)
    }

    /** Installs from a zip file the app can read (scripted runs push one into its files). */
    fun installZip(context: Context, file: File): DriverResult =
        if (file.isFile) {
            installToRoot(root(context), File(context.filesDir, "drivers.tmp"), file.inputStream())
        } else {
            DriverResult.Error("No file ${file.path}")
        }

    fun remove(context: Context, id: String) {
        if (!isDriverId(id)) return
        File(root(context), id).deleteRecursively()
    }

    internal fun installedIn(driversRoot: File): List<Driver> =
        driversRoot.listFiles().orEmpty().mapNotNull(::read).sortedBy { it.name }

    internal fun libraryIn(driversRoot: File, id: String): File? =
        if (isDriverId(id)) read(File(driversRoot, id))?.library else null

    internal fun installToRoot(
        driversRoot: File,
        stagingRoot: File,
        input: InputStream,
    ): DriverResult {
        stagingRoot.deleteRecursively()
        val result = runCatching { install(driversRoot, stagingRoot, input) }
            .getOrElse { DriverResult.Error("Not a zip archive (${it.message})") }
        stagingRoot.deleteRecursively()
        return result
    }

    /** Thrown for an archive that cannot be installed: its message is shown */
    private class Refused(message: String) : Exception(message)

    private fun install(driversRoot: File, stagingRoot: File, input: InputStream): DriverResult {
        val unpacked = File(stagingRoot, "unpacked").apply { mkdirs() }
        val extracted = try {
            unpack(input, unpacked)
        } catch (refused: Refused) {
            return DriverResult.Error(refused.message.orEmpty())
        }

        val metas = extracted.filter { it.substringAfterLast('/') == META }
        val metaPath = when (metas.size) {
            0 -> return DriverResult.Error("The archive has no $META")
            1 -> metas.single()
            else -> return DriverResult.Error("The archive has ${metas.size} $META files: ${metas.joinToString()}")
        }
        val meta = runCatching { JSONObject(File(unpacked, metaPath).readText()) }.getOrNull()
            ?: return DriverResult.Error("$metaPath is not valid JSON")
        val libraryName = meta.optString("libraryName").trim()
        if (libraryName.isEmpty()) {
            return DriverResult.Error("$metaPath names no libraryName")
        }
        val libraryPath = normalizeRelativePath(libraryName)
            ?.takeIf { it.endsWith(".so") }
            ?: return DriverResult.Error("Invalid driver library path in $META: $libraryName")
        // The library named in meta.json, relative to meta.json's folder
        val metaFolder = metaPath.substringBeforeLast('/', missingDelimiterValue = "")
        val library = File(unpacked, if (metaFolder.isEmpty()) libraryPath else "$metaFolder/$libraryPath")
        if (!library.isFile || library.length() <= 0L) {
            return DriverResult.Error("The driver library $libraryName named in $META is missing or empty")
        }

        val libraryLeaf = libraryPath.substringAfterLast('/')
        val id = driverId(meta.optString("name").trim().ifEmpty { libraryLeaf })
        val prepared = File(stagingRoot, "ready").apply { mkdirs() }
        library.copyTo(File(prepared, libraryLeaf))
        File(prepared, META).writeText(JSONObject(meta.toString()).put("libraryName", libraryLeaf).toString())

        driversRoot.mkdirs()
        val target = File(driversRoot, id)
        if (!replace(target, prepared, File(stagingRoot, "previous"))) {
            return DriverResult.Error("Could not save the driver")
        }
        return read(target)?.let(DriverResult::Ok)
            ?: DriverResult.Error("Could not read the installed driver")
    }

    /**
     * Extracts the archive's `meta.json` files and libraries into [unpacked]; their paths
     * there. Other files are not needed and are not extracted. Refuses an archive with an
     * unsafe or unusable entry name, more than [MAX_ENTRIES] entries or more than
     * [MAX_UNPACKED_BYTES] bytes extracted
     */
    private fun unpack(input: InputStream, unpacked: File): List<String> {
        val unpackedCanonical = unpacked.canonicalPath + File.separator
        val extracted = mutableListOf<String>()
        var entries = 0
        var bytes = 0L
        val buffer = ByteArray(COPY_BUFFER_BYTES)
        ZipInputStream(input.buffered()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                entries += 1
                if (entries > MAX_ENTRIES) throw Refused("The archive has more than $MAX_ENTRIES files")
                val path = normalizeRelativePath(entry.name)
                    ?: throw Refused("Archive contains an unsafe or unusable file path: ${entry.name}")
                if (entry.isDirectory || isIgnoredMetadataEntry(path)) continue
                val leaf = path.substringAfterLast('/')
                if (leaf != META && !leaf.endsWith(".so")) continue
                val destination = File(unpacked, path)
                if (!destination.canonicalPath.startsWith(unpackedCanonical)) {
                    throw Refused("Archive contains an unsafe file path: ${entry.name}")
                }
                destination.parentFile?.mkdirs()
                destination.outputStream().use { output ->
                    while (true) {
                        val read = zip.read(buffer)
                        if (read < 0) break
                        bytes += read
                        if (bytes > MAX_UNPACKED_BYTES) {
                            throw Refused("The archive unpacks to more than ${MAX_UNPACKED_BYTES shr 20} MiB")
                        }
                        output.write(buffer, 0, read)
                    }
                }
                extracted += path
            }
        }
        return extracted
    }

    /**
     * Puts [prepared] at [target]: an existing driver there is moved to [previous] first and
     * put back if the new one cannot be placed, so a failed install keeps the old driver
     */
    private fun replace(target: File, prepared: File, previous: File): Boolean {
        val hadPrevious = target.exists()
        if (hadPrevious && !target.renameTo(previous)) return false
        if (prepared.renameTo(target)) return true
        if (hadPrevious) previous.renameTo(target)
        return false
    }

    private fun read(folder: File): Driver? {
        if (!folder.isDirectory) return null
        val meta = runCatching { JSONObject(File(folder, META).readText()) }.getOrNull() ?: return null
        val leaf = normalizeRelativePath(meta.optString("libraryName"))
            ?.takeIf { '/' !in it && it.endsWith(".so") }
            ?: return null
        val library = File(folder, leaf)
        if (!library.isFile || library.length() <= 0L) return null
        val name = meta.optString("name").trim().ifEmpty { folder.name }
        return Driver(folder.name, name, meta.optString("driverVersion").trim(), library)
    }

    internal fun normalizeRelativePath(raw: String): String? {
        if (raw.isBlank() || raw.any { it == '\u0000' }) return null
        val unified = raw.trim().replace('\\', '/')
        if (unified.startsWith('/') || unified.contains(':')) return null
        val parts = mutableListOf<String>()
        for (segment in unified.split('/')) {
            when (segment) {
                "", "." -> continue
                ".." -> return null
                else -> parts += segment
            }
        }
        return parts.takeIf { it.isNotEmpty() }?.joinToString("/")
    }

    private fun isIgnoredMetadataEntry(normalizedPath: String): Boolean {
        val segments = normalizedPath.split('/')
        return segments.first() == "__MACOSX" || segments.last().startsWith("._")
    }

    /** A folder name from a driver's name: characters other than letters, digits, `.`, `_`
     *  and `-` become `-` (the rule drivers were always installed by) */
    private fun driverId(name: String): String {
        val id = name.replace(ID_UNSAFE, "-")
        return if (isDriverId(id)) id else DEFAULT_ID
    }

    /** A name [driverId] can give: a folder directly inside the drivers folder */
    internal fun isDriverId(id: String): Boolean =
        id.isNotEmpty() && id != "." && id != ".." && !ID_UNSAFE.containsMatchIn(id)
}
