#!/bin/zsh
# Copyright (C) 2026 Aydar Kamaltdinov
# SPDX-License-Identifier: GPL-3.0-only

# Builds FFmpeg's XMA decoders (xma1, xma2) as static libavcodec + libavutil for Frey's audio
# (core/crates/xma). Nothing else of FFmpeg is built.
#
# Usage: build_ffmpeg_xma.sh <ffmpeg source dir> <out dir> <host|android>
# The out dir gets include/ and lib/ (libavcodec.a, libavutil.a).
set -e
source_dir=${1:?ffmpeg source dir}
out=${2:?out dir}
target=${3:?host or android}
# Our change to the XMA decoder (tools/patches; FFmpeg is LGPL, the change is published with
# the code): applied once, to a source tree that does not have it yet
patch_file=${0:A:h}/patches/ffmpeg-xma-frame-by-frame.patch
if ! grep -q "Frey: a single stream" $source_dir/libavcodec/wmaprodec.c; then
  patch -d $source_dir -p1 < $patch_file
fi
build=$out/build
mkdir -p $build
out=${out:A}
cd $build

common=(
  --prefix=$out
  --disable-everything --enable-decoder=xma1,xma2
  --disable-programs --disable-doc --disable-avformat --disable-avdevice --disable-avfilter
  --disable-swscale --disable-swresample --disable-network --disable-autodetect
  --enable-static --disable-shared --enable-pic
)

case $target in
  host)
    $source_dir/configure $common
    ;;
  android)
    ndk=${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/28.2.13676358}
    bin=$ndk/toolchains/llvm/prebuilt/darwin-x86_64/bin
    $source_dir/configure $common \
      --enable-cross-compile --target-os=android --arch=aarch64 \
      --cc=$bin/aarch64-linux-android29-clang --ar=$bin/llvm-ar --ranlib=$bin/llvm-ranlib \
      --nm=$bin/llvm-nm --strip=$bin/llvm-strip
    ;;
  *) echo "target: host or android" >&2; exit 1 ;;
esac
make -j 4
make install
