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

    private fun root(context: Context): File = File(context.filesDir, "drivers")

    /** The installed drivers, by name. */
    fun installed(context: Context): List<Driver> =
        root(context).listFiles().orEmpty().mapNotNull { read(it) }.sortedBy { it.name }

    /** The library of the installed driver [id]; null for the system driver or a missing one. */
    fun library(context: Context, id: String): File? =
        id.takeIf { it.isNotEmpty() }?.let { read(File(root(context), it)) }?.library

    fun installZip(context: Context, uri: Uri): DriverResult {
        val input = context.contentResolver.openInputStream(uri) ?: return DriverResult.Error("Could not read the file")
        return install(context, input)
    }

    /** Installs from a zip file the app can read (scripted runs push one into its files). */
    fun installZip(context: Context, file: File): DriverResult =
        if (file.isFile) install(context, file.inputStream()) else DriverResult.Error("No file ${file.path}")

    fun remove(context: Context, id: String) {
        File(root(context), id).deleteRecursively()
    }

    private fun install(context: Context, input: InputStream): DriverResult {
        val staging = File(context.filesDir, "drivers.tmp")
        staging.deleteRecursively()
        staging.mkdirs()
        val extracted = runCatching {
            ZipInputStream(input.buffered()).use { zip ->
                while (true) {
                    val entry = zip.nextEntry ?: break
                    val name = entry.name.substringAfterLast('/')
                    if (entry.isDirectory || !(name == META || name.endsWith(".so"))) continue
                    File(staging, name).outputStream().use { zip.copyTo(it) }
                }
            }
        }
        if (extracted.isFailure) {
            staging.deleteRecursively()
            return DriverResult.Error("Not a zip archive")
        }
        val meta = runCatching { JSONObject(File(staging, META).readText()) }.getOrNull()
        val libraryName = meta?.optString("libraryName").orEmpty()
        if (meta == null || libraryName.isEmpty() || !File(staging, libraryName).isFile) {
            staging.deleteRecursively()
            return DriverResult.Error("The archive has no meta.json naming the driver library")
        }
        val id = (meta.optString("name").ifEmpty { libraryName }).replace(Regex("[^A-Za-z0-9._-]+"), "-")
        val target = File(root(context), id)
        target.deleteRecursively()
        target.parentFile?.mkdirs()
        if (!staging.renameTo(target)) {
            staging.deleteRecursively()
            return DriverResult.Error("Could not save the driver")
        }
        return read(target)?.let { DriverResult.Ok(it) } ?: DriverResult.Error("Could not read the installed driver")
    }

    private fun read(folder: File): Driver? {
        val meta = runCatching { JSONObject(File(folder, META).readText()) }.getOrNull() ?: return null
        val library = File(folder, meta.optString("libraryName"))
        if (!library.isFile) return null
        return Driver(folder.name, meta.optString("name").ifEmpty { folder.name }, meta.optString("driverVersion"), library)
    }
}
