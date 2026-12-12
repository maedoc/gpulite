#!/bin/bash
set -euxo pipefail

SRC_ROOT="$SRC_DIR"
rm -rf \
  "$SRC_ROOT/build" \
  "$SRC_ROOT/.venv" \
  "$SRC_ROOT/_build" \
  "$SRC_ROOT/_output" \
  "$SRC_ROOT/local-channel" \
  "$SRC_ROOT/cockle_wasm_env" \
  "$SRC_ROOT/CMakeCache.txt" \
  "$SRC_ROOT/CMakeFiles" \
  "$SRC_ROOT"/gpulite/*.so \
  "$SRC_ROOT"/gpulite/*.pyd \
  "$SRC_ROOT"/gpulite/*.dylib

BUILD_PYTHON="$BUILD_PREFIX/bin/python"
NANOBIND_DIR="$("$BUILD_PYTHON" -c 'import nanobind; print(nanobind.cmake_dir())')"

PY_INC="$(find "$PREFIX/include" -maxdepth 1 -type d -name 'python3.*' | sort | head -n 1)"
if [ -z "$PY_INC" ]; then
  echo "Could not find target Python headers under $PREFIX/include" >&2
  exit 1
fi
PY_VER_SHORT="$(basename "$PY_INC")"
TARGET_SP="${SP_DIR:-$PREFIX/lib/$PY_VER_SHORT/site-packages}"
PY_MM="${PY_VER_SHORT#python}"
PY_NODOT="${PY_MM//./}"
SOABI="cpython-${PY_NODOT}-wasm32-emscripten"

BUILD_DIR="$SRC_DIR/build-wasm"
STAGE_DIR="$SRC_DIR/stage-install"
CMAKE_RULES_OVERRIDE="$SRC_DIR/emscripten_shared_module.cmake"
rm -rf "$BUILD_DIR" "$STAGE_DIR"

cat > "$CMAKE_RULES_OVERRIDE" <<'EOF'
set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
set(CMAKE_SHARED_MODULE_SUFFIX ".so")
EOF

emcmake cmake \
  -S "$SRC_ROOT" \
  -B "$BUILD_DIR" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DCMAKE_USER_MAKE_RULES_OVERRIDE_CXX="$CMAKE_RULES_OVERRIDE" \
  -DCMAKE_MODULE_LINKER_FLAGS="-sEXPORTED_FUNCTIONS=_PyInit__gpulite_cpp" \
  -Dnanobind_DIR="$NANOBIND_DIR" \
  -DPython_EXECUTABLE="$BUILD_PYTHON" \
  -DPython_INCLUDE_DIR="$PY_INC" \
  -DPython_VERSION="$PY_MM" \
  -DPython_SOABI="$SOABI"

command cmake --build "$BUILD_DIR" --parallel "${CPU_COUNT:-4}"
command cmake --install "$BUILD_DIR" --prefix "$STAGE_DIR"

SO_PATH="$(find "$STAGE_DIR" -type f -name '_gpulite_cpp*.so' | head -n 1)"
if [ -z "$SO_PATH" ]; then
  echo "Built _gpulite_cpp*.so not found under $STAGE_DIR" >&2
  exit 1
fi

"$BUILD_PREFIX/bin/node" -e '
  const fs = require("fs");
  const bytes = fs.readFileSync(process.argv[1]);
  if (!WebAssembly.validate(bytes)) {
    throw new Error("Invalid WebAssembly binary: " + process.argv[1]);
  }
  const mod = new WebAssembly.Module(bytes);
  if (WebAssembly.Module.customSections(mod, "dylink.0").length !== 1) {
    throw new Error("Missing dylink.0 side-module section");
  }
  const exps = WebAssembly.Module.exports(mod).map(e => e.name);
  if (!exps.includes("PyInit__gpulite_cpp")) {
    throw new Error("PyInit__gpulite_cpp missing from WASM exports: " + exps.join(", "));
  }
  console.log("Verified WASM _gpulite_cpp side module:", bytes.length, "bytes, exports:", exps);
' "$SO_PATH"

SO_NAME="$(basename "$SO_PATH")"
DEST_PKG="$TARGET_SP/gpulite"
mkdir -p "$DEST_PKG/shaders" "$DEST_PKG/shaders_dl" "$DEST_PKG/dl" "$DEST_PKG/data"
install -m 755 "$SO_PATH" "$DEST_PKG/$SO_NAME"
for py in "$SRC_ROOT"/gpulite/*.py; do
  install -m 644 "$py" "$DEST_PKG/$(basename "$py")"
done
install -m 644 "$SRC_ROOT/gpulite/data/connectivity_76.npz" "$DEST_PKG/data/connectivity_76.npz"
for wgsl in "$SRC_ROOT"/gpulite/shaders_dl/*.wgsl; do
  install -m 644 "$wgsl" "$DEST_PKG/shaders_dl/$(basename "$wgsl")"
done
for py in "$SRC_ROOT"/gpulite/dl/*.py; do
  install -m 644 "$py" "$DEST_PKG/dl/$(basename "$py")"
done
for wgsl in "$SRC_ROOT"/gpulite/shaders/*.wgsl; do
  install -m 644 "$wgsl" "$DEST_PKG/shaders/$(basename "$wgsl")"
done

DIST_INFO_NAME="gpulite_cpp-${PKG_VERSION}.dist-info"
DIST_INFO="$TARGET_SP/$DIST_INFO_NAME"
mkdir -p "$DIST_INFO"
cat > "$DIST_INFO/METADATA" <<EOF
Metadata-Version: 2.1
Name: gpulite-cpp
Version: ${PKG_VERSION}
Summary: WebAssembly SIMD128 C++ + WebGPU MPR parameter sweep PoC
License: GPL-3.0-or-later
EOF
printf 'conda\n' > "$DIST_INFO/INSTALLER"

"$BUILD_PYTHON" - "$TARGET_SP" "$DIST_INFO_NAME" <<'PY'
import base64
import hashlib
import os
import sys

sp_dir, dist_info_name = sys.argv[1:]
pkg_dir = os.path.join(sp_dir, "gpulite")
entries = []
for root, _, files in sorted(os.walk(pkg_dir)):
    for fname in sorted(files):
        full = os.path.join(root, fname)
        entries.append(os.path.relpath(full, sp_dir).replace(os.sep, "/"))
entries.extend([
    f"{dist_info_name}/METADATA",
    f"{dist_info_name}/INSTALLER",
])
rows = []
for rel in entries:
    full = os.path.join(sp_dir, rel)
    with open(full, "rb") as f:
        data = f.read()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    rows.append(f"{rel},sha256={digest},{len(data)}\n")
rows.append(f"{dist_info_name}/RECORD,,\n")
with open(os.path.join(sp_dir, dist_info_name, "RECORD"), "w", encoding="utf-8") as f:
    f.writelines(rows)
PY
