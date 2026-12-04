#!/usr/bin/env bash
# Fetch Verilator without root (Debian/Ubuntu apt archives) into a cache
# directory whose path has no spaces (Verilator's wrapper and Makefiles do not
# tolerate spaces). The regression also accepts `verilator` on PATH or $VERILATOR.
set -euo pipefail
dest="${SHAPESHIFT_TOOLS:-$HOME/.cache/shapeshift-tools}"
mkdir -p "$dest/debs"
cd "$dest/debs"
apt-get download verilator
dpkg -x verilator_*.deb "$dest/verilator"
root="$dest/verilator/usr/share/verilator"
cp "$dest/verilator/usr/bin/verilator_bin" "$root/"
"$dest/verilator/usr/bin/verilator" --version
echo "Installed Verilator under $dest/verilator (VERILATOR_ROOT=$root)"
