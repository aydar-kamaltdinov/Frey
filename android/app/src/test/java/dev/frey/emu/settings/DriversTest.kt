// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.settings

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class DriversTest {
    private fun zipOf(vararg entries: Pair<String, ByteArray>): ByteArray {
        val buffer = ByteArrayOutputStream()
        ZipOutputStream(buffer).use { zip ->
            for ((name, bytes) in entries) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(bytes)
                zip.closeEntry()
            }
        }
        return buffer.toByteArray()
    }

    @Test
    fun installsNestedWindowsBackslashAndDotSlashArchiveIgnoringMacOsResourceForks() {
        val temp = Files.createTempDirectory("frey-drivers-test").toFile()
        try {
            val driversRoot = temp.resolve("drivers")
            val stagingRoot = temp.resolve("staging")
            val payload = byteArrayOf(0x7F, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte(), 1, 2)
            val metaJson = """
                {
                  "name": "AK Turnip 25.1.0",
                  "driverVersion": "1.19",
                  "libraryName": ".\\lib\\vulkan.adreno.so"
                }
            """.trimIndent().encodeToByteArray()

            val archive = zipOf(
                "__MACOSX/turnip/._meta.json" to "appledouble-junk".encodeToByteArray(),
                "__MACOSX/turnip/lib/._vulkan.adreno.so" to byteArrayOf(0),
                ".\\turnip\\meta.json" to metaJson,
                "turnip\\lib\\vulkan.adreno.so" to payload,
            )

            val result = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(archive))
            assertTrue("Expected Ok, got $result", result is DriverResult.Ok)
            val driver = (result as DriverResult.Ok).driver
            assertEquals("AK-Turnip-25.1.0", driver.id)
            assertEquals("AK Turnip 25.1.0", driver.name)
            assertEquals("1.19", driver.version)
            assertEquals("vulkan.adreno.so", driver.library.name)
            assertArrayEquals(payload, driver.library.readBytes())
            assertEquals(listOf(driver), Drivers.installedIn(driversRoot))
            assertEquals(driver.library, Drivers.libraryIn(driversRoot, driver.id))
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun rejectsPathTraversalInZipEntriesAndMetaLibraryName() {
        val temp = Files.createTempDirectory("frey-drivers-traversal").toFile()
        try {
            val driversRoot = temp.resolve("drivers")
            val stagingRoot = temp.resolve("staging")
            val elf = byteArrayOf(0x7F, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte())

            val zipSlip = zipOf(
                "meta.json" to """{"name":"Bad","libraryName":"evil.so"}""".encodeToByteArray(),
                "../evil.so" to elf,
            )
            val slipResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(zipSlip))
            assertTrue("Expected Error for zip-slip entry, got $slipResult", slipResult is DriverResult.Error)

            val metaTraversal = zipOf(
                "meta.json" to """{"name":"Bad","libraryName":"../evil.so"}""".encodeToByteArray(),
                "evil.so" to elf,
            )
            val metaResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(metaTraversal))
            assertTrue("Expected Error for traversal libraryName, got $metaResult", metaResult is DriverResult.Error)

            assertNull(Drivers.libraryIn(driversRoot, "../outside"))
            assertTrue(Drivers.installedIn(driversRoot).isEmpty())
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun rejectsEmptyOrMissingDriverLibrary() {
        val temp = Files.createTempDirectory("frey-drivers-empty").toFile()
        try {
            val driversRoot = temp.resolve("drivers")
            val stagingRoot = temp.resolve("staging")

            val emptySo = zipOf(
                "meta.json" to """{"name":"Empty","libraryName":"vulkan.adreno.so"}""".encodeToByteArray(),
                "vulkan.adreno.so" to ByteArray(0),
            )
            val emptyResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(emptySo))
            assertTrue("Expected Error for 0-byte .so, got $emptyResult", emptyResult is DriverResult.Error)

            val missingSo = zipOf(
                "meta.json" to """{"name":"Missing","libraryName":"vulkan.adreno.so"}""".encodeToByteArray(),
            )
            val missingResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(missingSo))
            assertTrue("Expected Error for missing .so, got $missingResult", missingResult is DriverResult.Error)
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun aDriverNamedWithTrailingSymbolsStaysUsableAfterInstall() {
        val temp = Files.createTempDirectory("frey-drivers-id").toFile()
        try {
            val driversRoot = temp.resolve("drivers")
            val archive = zipOf(
                "meta.json" to """{"name":"Turnip (R1)","libraryName":"vulkan.so"}""".encodeToByteArray(),
                "vulkan.so" to byteArrayOf(1),
            )
            val result = Drivers.installToRoot(driversRoot, temp.resolve("staging"), ByteArrayInputStream(archive))
            val driver = (result as DriverResult.Ok).driver
            assertEquals("Turnip-R1-", driver.id)
            assertEquals(driver.library, Drivers.libraryIn(driversRoot, driver.id))
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test
    fun rejectsArchivesWithSeveralMetaFilesOrTooManyEntries() {
        val temp = Files.createTempDirectory("frey-drivers-bounds").toFile()
        try {
            val driversRoot = temp.resolve("drivers")
            val stagingRoot = temp.resolve("staging")
            val meta = """{"name":"A","libraryName":"a.so"}""".encodeToByteArray()
            val twoMetas = zipOf("a/meta.json" to meta, "a/a.so" to byteArrayOf(1), "b/meta.json" to meta)
            val twoResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(twoMetas))
            assertTrue("Expected Error for two meta.json, got $twoResult", twoResult is DriverResult.Error)

            val many = (0..4096).map { "junk/$it.txt" to byteArrayOf() }.toTypedArray()
            val manyResult = Drivers.installToRoot(driversRoot, stagingRoot, ByteArrayInputStream(zipOf(*many)))
            assertTrue("Expected Error for too many entries, got $manyResult", manyResult is DriverResult.Error)
            assertTrue(Drivers.installedIn(driversRoot).isEmpty())
        } finally {
            temp.deleteRecursively()
        }
    }
}
