package dev.frey.emu.core

/**
 * The Rust core (`libfrey.so`, crate `frey-jni`).
 *
 * Every function that takes a descriptor takes ownership of it: pass
 * `ParcelFileDescriptor.detachFd()`, never a descriptor the app still closes.
 */
object NativeCore {
    /** `default.xex` of an extracted folder */
    const val KIND_EXECUTABLE = 0

    /** `.iso` disc image */
    const val KIND_DISC_IMAGE = 1

    /** CON/LIVE/PIRS package: Games on Demand header or XBLA */
    const val KIND_PACKAGE = 2

    init {
        System.loadLibrary("frey")
    }

    /** Library metadata record, see [dev.frey.emu.library.MetadataRecord]. */
    external fun readMetadata(fd: Int, kind: Int): ByteArray?
}
