//! JNI entry points of `libfrey.so` for the Android app (`dev.frey.emu.core.NativeCore`).
//!
//! The app walks the games directory through the Storage Access Framework and hands us one
//! descriptor per candidate; we take ownership of it, read the metadata and close it.

mod record;

use std::fs::File;
use std::os::fd::FromRawFd;
use std::sync::Arc;

use frey_formats::game::{self, DumpFormat};
use frey_formats::storage::{FileStorage, ReadAt};
use frey_formats::volume::gdfx::GdfxVolume;
use frey_formats::volume::Volume;
use frey_formats::xcontent::{self, VolumeDescriptor, XContentHeader};
use frey_formats::Result;
use jni::objects::JClass;
use jni::sys::{jbyteArray, jint};
use jni::JNIEnv;

/// What the descriptor is, as the app found it (`NativeCore.KIND_*`).
const KIND_EXECUTABLE: jint = 0;
const KIND_DISC_IMAGE: jint = 1;
const KIND_PACKAGE: jint = 2;

fn read(fd: jint, kind: jint) -> Result<Vec<u8>> {
    // SAFETY: the app detached this descriptor for us; nothing else closes it
    let file = unsafe { File::from_raw_fd(fd) };
    let storage: Arc<dyn ReadAt> = Arc::new(FileStorage::new(file)?);
    match kind {
        KIND_EXECUTABLE => {
            let metadata = game::executable_metadata(storage.as_ref())?;
            Ok(record::game(&metadata, DumpFormat::Folder.label()))
        }
        KIND_DISC_IMAGE => {
            let volume = GdfxVolume::open(storage)?;
            let executable = volume.open(game::EXECUTABLE)?;
            let metadata = game::executable_metadata(executable.as_ref())?;
            Ok(record::game(&metadata, DumpFormat::DiscImage.label()))
        }
        KIND_PACKAGE => {
            if xcontent::signature(&storage.read_vec(0, 4)?).is_none() {
                return Ok(record::not_a_game());
            }
            let header = XContentHeader::read(storage.as_ref())?;
            if !header.kind.is_game() {
                return Ok(record::not_a_game());
            }
            let format = match header.descriptor {
                VolumeDescriptor::Svod { .. } => DumpFormat::GamesOnDemand,
                VolumeDescriptor::Stfs(_) => DumpFormat::Package(header.kind),
            };
            let metadata = game::package_metadata(storage.as_ref())?;
            Ok(record::game(&metadata, format.label()))
        }
        other => Ok(record::error(&format!("unknown descriptor kind {other}"))),
    }
}

#[no_mangle]
pub extern "system" fn Java_dev_frey_emu_core_NativeCore_readMetadata(
    env: JNIEnv,
    _class: JClass,
    fd: jint,
    kind: jint,
) -> jbyteArray {
    let bytes = match read(fd, kind) {
        Ok(bytes) => bytes,
        Err(error) => record::error(&error.to_string()),
    };
    match env.byte_array_from_slice(&bytes) {
        Ok(array) => array.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}
