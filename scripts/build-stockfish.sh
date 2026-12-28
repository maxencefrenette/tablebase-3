#!/bin/sh
# Build from the pinned upstream release with NNUE evaluation on both sides.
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
net=nn-82215d0fd0df.nnue
if [ ! -f "$net" ]; then
    curl -fsSL "https://raw.githubusercontent.com/official-stockfish/networks/master/$net" -o "$net.tmp"
    mv "$net.tmp" "$net"
fi
echo "82215d0fd0df3cde17fc47ac024c5b5736823ec390200abdd705c44660c69ee4  $net" | shasum -a 256 -c -
# This release predates the Apple Silicon Makefile target.
set --
case "$(uname -m)" in
    arm64|aarch64) set -- -DUSE_NEON ;;
    x86_64) set -- -DUSE_SSE2 ;;
esac
"${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -DIS_64BIT -DUSE_POPCNT "$@" \
    -I"$root/crates/probe/include" *.cpp syzygy/*.cpp nnue/*.cpp nnue/features/*.cpp \
    "$root/target/release/libtablebase_probe.a" -pthread -o ../stockfish
mv ../stockfish "$root/target/release/stockfish-12-nnue"
