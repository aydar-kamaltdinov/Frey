// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Builds the C shim (shim/xma_shim.c) and links FFmpeg's static libavcodec and libavutil,
//! built by tools/build_ffmpeg_xma.sh. Their place: env FREY_FFMPEG_DIR, else
//! frey-private/third_party/ffmpeg-<host|android> next to the repository.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let target = std::env::var("TARGET").expect("TARGET");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let flavour = if target.contains("android") {
        "android"
    } else {
        "host"
    };
    let ffmpeg = std::env::var("FREY_FFMPEG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            manifest.join(format!(
                "../../../../frey-private/third_party/ffmpeg-{flavour}"
            ))
        });
    println!("cargo:rerun-if-changed=shim/xma_shim.c");
    println!("cargo:rerun-if-env-changed=FREY_FFMPEG_DIR");

    // The C compiler cargo-ndk names for the target, else the host's
    let underscored = target.replace('-', "_");
    let cc = std::env::var(format!("CC_{target}"))
        .or_else(|_| std::env::var(format!("CC_{underscored}")))
        .or_else(|_| std::env::var("CC"))
        .unwrap_or_else(|_| "cc".into());
    let ar = std::env::var(format!("AR_{target}"))
        .or_else(|_| std::env::var(format!("AR_{underscored}")))
        .unwrap_or_else(|_| "ar".into());
    // Target flags (cargo-ndk passes the target and sysroot this way)
    let flags: Vec<String> = std::env::var(format!("CFLAGS_{target}"))
        .or_else(|_| std::env::var(format!("CFLAGS_{underscored}")))
        .or_else(|_| std::env::var("CFLAGS"))
        .unwrap_or_default()
        .split_whitespace()
        .map(String::from)
        .collect();
    let object = out.join("xma_shim.o");
    let status = Command::new(&cc)
        .args(&flags)
        .args(["-O2", "-fPIC", "-c"])
        .arg(manifest.join("shim/xma_shim.c"))
        .arg("-I")
        .arg(ffmpeg.join("include"))
        .arg("-o")
        .arg(&object)
        .status()
        .expect("C compiler");
    assert!(status.success(), "compiling the XMA shim with {cc}");
    let library = out.join("libfrey_xma_shim.a");
    let _ = std::fs::remove_file(&library);
    let status = Command::new(&ar)
        .arg("crs")
        .arg(&library)
        .arg(&object)
        .status()
        .expect("ar");
    assert!(status.success(), "archiving the XMA shim with {ar}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=frey_xma_shim");
    println!(
        "cargo:rustc-link-search=native={}",
        ffmpeg.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=avcodec");
    println!("cargo:rustc-link-lib=static=avutil");
    if !target.contains("apple") {
        println!("cargo:rustc-link-lib=m");
    }
}
