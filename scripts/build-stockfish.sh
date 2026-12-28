#!/bin/sh
# Build from the pinned upstream release with classical evaluation on both sides.
set -eu
cd "$(dirname "$0")/.."
cargo build --release -p tablebase-probe
root=$PWD
mkdir -p target/stockfish-12
cd target/stockfish-12
if [ ! -f source.tar.gz ]; then
    curl -fsSL https://codeload.github.com/official-stockfish/Stockfish/tar.gz/refs/tags/sf_12 -o source.tmp
    mv source.tmp source.tar.gz
fi
echo 'd1ec11d1cb8dfc5b33bcd6ec89ed0bafb3951cc1690851448a2696caa2022899  source.tar.gz' | shasum -a 256 -c -
tar -xzf source.tar.gz
cd Stockfish-sf_12/src
patch -p1 < "$root/scripts/stockfish-12.patch"
# This release predates the Apple Silicon Makefile target.
"${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -DIS_64BIT -DUSE_POPCNT -DNNUE_EMBEDDING_OFF \
    -I"$root/crates/probe/include" *.cpp syzygy/*.cpp nnue/*.cpp nnue/features/*.cpp \
    "$root/target/release/libtablebase_probe.a" -pthread -o ../stockfish
mv ../stockfish "$root/target/release/stockfish-12-classical"
