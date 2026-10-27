package dev.frey.emu.settings

import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.File
import java.util.zip.ZipInputStream

/** A Vulkan driver package the user added (`files/drivers/<id>/`). */
data class InstalledDriver(
    val id: String,
    val name: String,
    val version: String,
    val description: String,
    /** The driver library inside the app's storage */
    val library: File,
)

/**
 * Vulkan drivers kept in the app's own storage, one folder each: the package's `meta.json`
 * and its library (e.g. Turnip's `libvulkan_freedreno.so`). Packages are the zips Eden and
 * other emulators take: `meta.json` names the library (`libraryName`).
 */
class DriverStore(private val context: Context) {
    private val root = File(context.filesDir, DRIVERS)

    /** Installed drivers, by name. */
    fun installed(): List<InstalledDriver> =
        root.listFiles().orEmpty()
            .filter { it.isDirectory }
            .mapNotNull { read(it) }
            .sortedBy { it.name.lowercase() }

    /** The installed driver with [id], if it is still there. */
    fun find(id: String?): InstalledDriver? =
        id?.let { File(root, it) }?.takeIf { it.isDirectory }?.let { read(it) }

    /**
     * Unpacks the zip at [uri] into its own folder; the driver, or an error message for the
     * user. A package with the same name and version replaces the old one.
     */
    fun install(uri: Uri): Result<InstalledDriver> = runCatching {
        val staging = File(root, ".incoming").apply { deleteRecursively(); mkdirs() }
        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: error("файл не открылся")
            ZipInputStream(input.buffered()).use { zip ->
                while (true) {
                    val entry = zip.nextEntry ?: break
                    // Flat packages only: no folders, no paths out of the staging folder
                    val name = File(entry.name).name
                    if (entry.isDirectory || name.isEmpty() || name.startsWith(".")) continue
                    File(staging, name).outputStream().use { zip.copyTo(it) }
                }
            }
            val meta = File(staging, META).takeIf { it.isFile }
                ?: error("в архиве нет meta.json")
            val json = JSONObject(meta.readText())
            val libraryName = json.optString("libraryName").ifEmpty { error("в meta.json нет libraryName") }
            if (!File(staging, File(libraryName).name).isFile) error("в архиве нет $libraryName")
            val name = json.optString("name").ifEmpty { libraryName }
            val id = folderName("$name ${json.optString("driverVersion")}")
            val target = File(root, id)
            target.deleteRecursively()
            if (!staging.renameTo(target)) error("не удалось сохранить драйвер")
            read(target) ?: error("пакет не читается")
        } finally {
            staging.deleteRecursively()
        }
    }

    /** Removes an installed driver. */
    fun remove(driver: InstalledDriver) {
        File(root, driver.id).deleteRecursively()
    }

    private fun read(folder: File): InstalledDriver? = runCatching {
        val json = JSONObject(File(folder, META).readText())
        val library = File(folder, File(json.getString("libraryName")).name)
        if (!library.isFile) return null
        InstalledDriver(
            id = folder.name,
            name = json.optString("name").ifEmpty { library.name },
            version = json.optString("driverVersion"),
            description = json.optString("description"),
            library = library,
        )
    }.getOrNull()

    private fun folderName(text: String): String =
        text.trim().replace(Regex("[^A-Za-z0-9._-]+"), "_").take(MAX_FOLDER_NAME).ifEmpty { "driver" }

    private companion object {
        const val DRIVERS = "drivers"
        const val META = "meta.json"
        const val MAX_FOLDER_NAME = 80
    }
}
