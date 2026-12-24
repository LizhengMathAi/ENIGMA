#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tool="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64"
export LD_LIBRARY_PATH="$tool/lib:${LD_LIBRARY_PATH:-}"
arch=${ARCH:-aarch64}
out=${OUT:-bin}
mkdir -p "$out"
flags=(-x c++ -std=c++17 -fno-exceptions -fno-rtti -nostdlib++ -O3 -ffp-contract=off
       -fno-math-errno -fno-trapping-math -Wall -Werror -Wno-unused-function
       -fPIE -pie -Wl,-z,max-page-size=16384 -Wl,--build-id=sha1 -Wl,-s)
if [[ "$arch" == x86_64 ]]; then flags+=(-mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma); fi
build() {
    "$tool/bin/$arch-linux-android30-clang" "${flags[@]}" -o "$out/$1.bin" "${@:2}" -lm
}
build plain native/plain/main.cpp
flags+=(-fno-strict-aliasing)
build trim native/trim/main.cpp
build test native/trim/test.cpp
build cache native/cache.cpp
