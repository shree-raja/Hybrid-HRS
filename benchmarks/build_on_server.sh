#!/bin/bash
# Build hrs_sim on the machine that holds the traces.
# LightGBM is installed under third_party/, which is not part of the source tree.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="$ROOT/third_party/lightgbm-install"
LGBM_SRC="$ROOT/third_party/LightGBM"
JOBS="$(nproc 2>/dev/null || echo 2)"
STAMP="$PREFIX/.openmp-on"

need_lgbm=0
if [[ ! -f "$PREFIX/lib/lib_lightgbm.a" && ! -f "$PREFIX/lib64/lib_lightgbm.a" ]]; then
  need_lgbm=1
fi
if [[ ! -f $STAMP ]]; then
  need_lgbm=1
fi

if [[ $need_lgbm -eq 1 ]]; then
  mkdir -p "$ROOT/third_party"
  if [[ ! -d "$LGBM_SRC/.git" ]]; then
    git clone --branch v4.6.0 --depth 1 https://github.com/microsoft/LightGBM.git "$LGBM_SRC"
  fi
  git -C "$LGBM_SRC" submodule update --init --recursive
  rm -rf "$LGBM_SRC/build" "$PREFIX"
  mkdir -p "$PREFIX"
  cmake -S "$LGBM_SRC" -B "$LGBM_SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DUSE_OPENMP=ON \
    -DBUILD_STATIC_LIB=ON \
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
  cmake --build "$LGBM_SRC/build" -j"$JOBS"
  cmake --install "$LGBM_SRC/build"
  touch "$STAMP"
fi

if [[ -f "$PREFIX/lib64/lib_lightgbm.a" && ! -f "$PREFIX/lib/lib_lightgbm.a" ]]; then
  mkdir -p "$PREFIX/lib"
  ln -sfn ../lib64/lib_lightgbm.a "$PREFIX/lib/lib_lightgbm.a"
fi

export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
cmake -S "$ROOT" -B "$ROOT/build" -DLGBM_ROOT="$PREFIX"
cmake --build "$ROOT/build" -j"$JOBS"
"$ROOT/build/hrs_selftest"
echo "built $ROOT/build/hrs_sim"
echo "LightGBM OpenMP is on; hrs and hr train with --process-threads"
