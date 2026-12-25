#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to r27d}"
: "${BT:?Set BT to the Android Build Tools 35.0.0 directory}"
: "${PLATFORM:?Set PLATFORM to the API 35 android.jar}"
: "${OUT:?Set OUT to a directory outside the source tree}"
: "${KEYSTORE:?Use a private signing keystore}"
: "${KS_PASS:?Supply the key and keystore password in the environment}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
work="$(mktemp -d "$OUT/build.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
tool="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64"
export LD_LIBRARY_PATH="$tool/lib:${LD_LIBRARY_PATH:-}"
abi=${ABI:-arm64-v8a}
flags=(-fPIC -shared -fvisibility=hidden -std=c++17 -fno-exceptions -fno-rtti -nostdlib++
    -O3 -ffp-contract=off -fno-math-errno -fno-trapping-math -Werror -Wall
    -Wno-unused-function -Wl,--no-undefined,-z,max-page-size=16384 -Wl,--build-id=sha1 -Wl,-s)
case "$abi" in
  arm64-v8a) arch=aarch64 ;;
  x86_64) arch=x86_64; flags+=(-mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma) ;;
  *) exit 2 ;;
esac
mkdir -p "$work"/{classes,dex,assets} "$work/lib/$abi"
cp ../data/manifest.json licenses/QWEN-LICENSE.txt "$work/assets/"
cp ../../../LICENSE "$work/assets/ENIGMA-LICENSE.txt"
for mode in plain trim; do
    if [[ "$mode" == trim ]]; then flags+=(-fno-strict-aliasing); fi
    "$tool/bin/$arch-linux-android30-clang" "${flags[@]}" -I"../native/$mode" \
        "-DGRAPH=\"$mode\"" bridge.cpp -lm -o "$work/lib/$abi/lib$mode.so"
done
"$BT/aapt2" compile --dir res -o "$work/res.zip"
"$BT/aapt2" link -o "$work/base.apk" -I "$PLATFORM" --manifest AndroidManifest.xml \
    -A "$work/assets" --java "$work" "$work/res.zip"
java -m jdk.compiler/com.sun.tools.javac.Main -encoding UTF-8 -source 8 -target 8 \
    -bootclasspath "$PLATFORM:$BT/core-lambda-stubs.jar" -d "$work/classes" "$work/org/enigma/pixel/R.java" src/*.java
"$BT/d8" --release --min-api 30 --lib "$PLATFORM" --output "$work/dex" "$work"/classes/org/enigma/pixel/*.class
(cd "$work" && cp dex/classes.dex . && zip -q base.apk classes.dex lib/"$abi"/*.so)
"$BT/zipalign" -f -P 16 4 "$work/base.apk" "$work/aligned.apk"
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass env:KS_PASS --key-pass env:KS_PASS \
    --out "$OUT/ENIGMA-$abi.apk" "$work/aligned.apk"
"$BT/apksigner" verify --verbose --print-certs "$OUT/ENIGMA-$abi.apk"
