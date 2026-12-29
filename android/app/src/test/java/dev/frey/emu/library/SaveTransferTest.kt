// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

package dev.frey.emu.library

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class SaveTransferTest {
    @get:Rule
    val temporary = TemporaryFolder()

    private val title = "454107D9"
    private val alice = "E000000000000001"
    private val bob = "E000000000000002"

    private fun write(root: File, path: String, text: String) {
        File(root, path).apply { parentFile?.mkdirs() }.writeText(text)
    }

    private fun profilesWithSaves(): File {
        val profiles = temporary.newFolder("profiles")
        write(profiles, "$alice/content/$title/00000001/career/display-name", "Career")
        write(profiles, "$alice/content/$title/00000001/career/files/save.dat", "alice progress")
        write(profiles, "$alice/settings/$title.bin", "alice settings")
        write(profiles, "${SaveTransfer.NO_PROFILE_XUID}/content/$title/00000001/shared/files/x.dat", "shared")
        // Another game's saves must not travel
        write(profiles, "$alice/content/4D5307D5/00000001/other/files/y.dat", "other game")
        return profiles
    }

    @Test
    fun clearOnlyRemovesTheSelectedGameForTheCurrentPlayerAndOwnerlessSaves() {
        val profiles = profilesWithSaves()
        write(profiles, "$alice/achievements/$title", "earned")
        write(profiles, "$alice/gamertag", "Alice")
        write(profiles, "signed-in", alice)
        write(profiles, "$bob/content/$title/00000001/profile/files/save", "Bob")
        write(profiles, "$bob/achievements/$title", "earned")
        write(profiles, "$alice/achievements/4D5307D5", "other")
        val data = GameData(profiles, alice, title.lowercase())
        data.clear()
        data.clear()
        assertFalse(data.content.exists())
        assertFalse(data.shared.exists())
        assertFalse(data.settings.exists())
        assertFalse(File(profiles, "$alice/achievements/$title").exists())
        assertEquals("Alice", File(profiles, "$alice/gamertag").readText())
        assertEquals(alice, File(profiles, "signed-in").readText())
        assertEquals("Bob", File(profiles, "$bob/content/$title/00000001/profile/files/save").readText())
        assertTrue(File(profiles, "$bob/achievements/$title").exists())
        assertTrue(File(profiles, "$alice/achievements/4D5307D5").exists())
        assertTrue(File(profiles, "$alice/content/4D5307D5/00000001/other/files/y.dat").exists())
    }

    @Test
    fun clearRejectsInvalidIdentifiers() {
        val profiles = profilesWithSaves()
        for (invalid in listOf("", "..", "00000000", "../$title", "1234567G")) {
            assertTrue(runCatching { GameData(profiles, alice, invalid).clear() }.exceptionOrNull() is IllegalArgumentException)
        }
        assertTrue(runCatching { GameData(profiles, "../$alice", title).clear() }.exceptionOrNull() is IllegalArgumentException)
        assertTrue(GameData(profiles, alice, title).content.exists())
    }

    @Test
    fun clearDoesNotFollowLinksToAnotherGame() {
        val profiles = profilesWithSaves()
        val data = GameData(profiles, alice, title)
        val other = GameData(profiles, alice, "4D5307D5")
        Files.createSymbolicLink(data.content.resolve("link").toPath(), other.content.toPath())
        data.clear()
        assertTrue(other.content.resolve("00000001/other/files/y.dat").isFile)
    }

    private fun exported(profiles: File, xuid: String = alice): ByteArray =
        ByteArrayOutputStream().also { SaveTransfer.export(profiles, xuid, "Alice", title, "test", it) }.toByteArray()

    @Test
    fun exports_one_games_saves_with_a_manifest() {
        val zip = exported(profilesWithSaves())
        val manifest = SaveTransfer.readManifest(ByteArrayInputStream(zip))!!
        assertEquals(title, manifest.titleId)
        assertEquals(alice, manifest.xuid)
        assertEquals("Alice", manifest.gamertag)
        val names = java.util.zip.ZipInputStream(ByteArrayInputStream(zip)).use { z ->
            generateSequence { z.nextEntry }.map { it.name }.toList()
        }
        assertTrue(names.contains("profile/content/$title/00000001/career/files/save.dat"))
        assertTrue(names.contains("profile/settings/$title.bin"))
        assertTrue(names.contains("shared/content/$title/00000001/shared/files/x.dat"))
        assertFalse(names.any { it.contains("4D5307D5") })
    }

    @Test
    fun import_replaces_packages_keeps_others_and_backs_up() {
        val source = profilesWithSaves()
        val zip = exported(source)
        val target = temporary.newFolder("device2", "profiles")
        // Bob already has the career package with an extra file and another package
        write(target, "$bob/content/$title/00000001/career/files/old.dat", "bob old")
        write(target, "$bob/content/$title/00000001/second/files/keep.dat", "bob second")
        val files = SaveTransfer.import(target, bob, "Bob", title, "test") { ByteArrayInputStream(zip) }
        assertEquals(4, files)
        assertEquals("alice progress", File(target, "$bob/content/$title/00000001/career/files/save.dat").readText())
        assertFalse(File(target, "$bob/content/$title/00000001/career/files/old.dat").exists())
        assertEquals("bob second", File(target, "$bob/content/$title/00000001/second/files/keep.dat").readText())
        assertEquals("alice settings", File(target, "$bob/settings/$title.bin").readText())
        assertEquals("shared", File(target, "${SaveTransfer.NO_PROFILE_XUID}/content/$title/00000001/shared/files/x.dat").readText())
        val backups = File(target.parentFile, "save-backups").listFiles()!!
        assertEquals(1, backups.size)
        val backup = SaveTransfer.readManifest(backups[0].inputStream())!!
        assertEquals(bob, backup.xuid)
    }

    @Test
    fun aTruncatedArchiveCannotReplaceLiveSaves() {
        val zip = exported(profilesWithSaves())
        val target = temporary.newFolder("truncated", "profiles")
        val old = "$bob/content/$title/00000001/career/files/old.dat"
        write(target, old, "original")
        // Drop only the end-of-central-directory record. All local entries still look complete.
        val truncated = zip.copyOf(zip.size - 22)
        val result = runCatching {
            SaveTransfer.import(target, bob, "Bob", title, "test") { ByteArrayInputStream(truncated) }
        }
        assertTrue(result.isFailure)
        assertEquals("original", target.resolve(old).readText())
        assertFalse(target.resolve("$bob/settings/$title.bin").exists())
    }

    @Test
    fun failurePublishingSettingsRollsBackAlreadyReplacedPackages() {
        val zip = exported(profilesWithSaves())
        val target = temporary.newFolder("rollback", "profiles")
        val old = "$bob/content/$title/00000001/career/files/old.dat"
        write(target, old, "original")
        // A file occupies the settings parent, so publishing the second replacement fails.
        write(target, "$bob/settings", "unrelated")
        val result = runCatching {
            SaveTransfer.import(target, bob, "Bob", title, "test") { ByteArrayInputStream(zip) }
        }
        assertTrue(result.isFailure)
        assertEquals("original", target.resolve(old).readText())
        assertFalse(target.resolve("$bob/content/$title/00000001/career/files/save.dat").exists())
        assertEquals("unrelated", target.resolve("$bob/settings").readText())
        assertEquals(listOf(bob), target.list()?.toList())
    }

    @Test
    fun importOpensTheSourceOnceAndKeepsNestedSettingsInsideThePackage() {
        val source = profilesWithSaves()
        val nested = "content/$title/00000001/career/files/settings/$title.bin"
        write(source, "$alice/$nested", "nested")
        val zip = exported(source)
        val target = temporary.newFolder("single", "profiles")
        var opens = 0
        SaveTransfer.import(target, bob, "Bob", title, "test") {
            check(++opens == 1)
            ByteArrayInputStream(zip)
        }
        assertEquals("nested", target.resolve("$bob/$nested").readText())
        assertEquals("alice settings", target.resolve("$bob/settings/$title.bin").readText())
    }

    @Test
    fun importRejectsRedirectedParents() {
        val zip = exported(profilesWithSaves())
        val target = temporary.newFolder("redirected", "profiles")
        val other = temporary.newFolder("other")
        val old = "$title/00000001/career/files/old.dat"
        write(other, old, "original")
        target.resolve(bob).mkdir()
        Files.createSymbolicLink(target.resolve("$bob/content").toPath(), other.toPath())
        val result = runCatching {
            SaveTransfer.import(target, bob, "Bob", title, "test") { ByteArrayInputStream(zip) }
        }
        assertTrue(result.isFailure)
        assertEquals("original", other.resolve(old).readText())
    }

    @Test
    fun changingTheManifestAfterPreviewAbortsImport() {
        val source = profilesWithSaves()
        val expected = SaveTransfer.readManifest(ByteArrayInputStream(exported(source)))!!
        val changed = exported(source, bob)
        val target = temporary.newFolder("changed", "profiles")
        val result = runCatching {
            SaveTransfer.import(target, bob, "Bob", title, "test", expected) { ByteArrayInputStream(changed) }
        }
        assertTrue(result.isFailure)
        assertTrue(target.listFiles()!!.isEmpty())
    }

    @Test
    fun failedBackupLeavesOriginalPackagesIntact() {
        val zip = exported(profilesWithSaves())
        val target = temporary.newFolder("backup", "profiles")
        val old = "$bob/content/$title/00000001/career/files/old.dat"
        write(target, old, "original")
        target.parentFile!!.resolve("save-backups").writeText("unrelated")
        val result = runCatching {
            SaveTransfer.import(target, bob, "Bob", title, "test") { ByteArrayInputStream(zip) }
        }
        assertTrue(result.isFailure)
        assertEquals("original", target.resolve(old).readText())
        assertFalse(target.resolve("$bob/settings/$title.bin").exists())
    }

    @Test
    fun an_archive_for_another_game_or_leaving_its_place_is_refused() {
        val target = temporary.newFolder("device2", "profiles")
        val source = exported(profilesWithSaves())
        val evil = ByteArrayOutputStream().also { out ->
            ZipOutputStream(out).use { z ->
                z.putNextEntry(ZipEntry(SaveTransfer.MANIFEST))
                z.write("""{"format":1,"titleId":"$title","xuid":"$alice","gamertag":"A"}""".toByteArray())
                z.putNextEntry(ZipEntry("profile/content/$title/00000001/x/../../../../../escape.txt"))
                z.write("no".toByteArray())
            }
        }.toByteArray()
        try {
            SaveTransfer.import(target, alice, "A", title, "test") { ByteArrayInputStream(evil) }
            fail("an entry leaving the save place was accepted")
        } catch (expected: IllegalArgumentException) {
        }
        assertFalse(File(target.parentFile, "escape.txt").exists())
        assertTrue(target.listFiles()!!.isEmpty())
        try {
            SaveTransfer.import(target, alice, "A", "4D5307D5", "test") { ByteArrayInputStream(source) }
            fail("another game's saves were accepted")
        } catch (expected: IllegalArgumentException) {
        }
    }

    @Test
    fun a_file_without_manifest_is_not_a_save_archive() {
        val plain = ByteArrayOutputStream().also { out ->
            ZipOutputStream(out).use { z -> z.putNextEntry(ZipEntry("readme.txt")); z.write(1) }
        }.toByteArray()
        assertNull(SaveTransfer.readManifest(ByteArrayInputStream(plain)))
        assertNull(SaveTransfer.readManifest(ByteArrayInputStream("not a zip".toByteArray())))
    }
}
