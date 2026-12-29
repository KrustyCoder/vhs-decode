#!/bin/sh
# ld-compress needs the multithreaded encoder added in FLAC 1.5.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
python3 - <<'PY'
from urllib.request import urlretrieve

urlretrieve("https://downloads.xiph.org/releases/flac/flac-1.5.0.tar.xz", "flac.tar.xz")
PY
echo 'f2c1c76592a82ffff8413ba3c4a1299b6c7ab06c734dee03fd88630485c2b920  flac.tar.xz' | sha256sum -c -
python3 -m tarfile -e flac.tar.xz
cd flac-1.5.0
./configure --disable-shared --disable-cpplibs --disable-doxygen-docs \
    --enable-ogg --disable-examples --disable-asm-optimizations --quiet
make -j2 -C src/libFLAC
make -j2 -C src/share
make -j2 -C src/flac
install -s src/flac/flac /usr/local/bin/flac
flac --version
