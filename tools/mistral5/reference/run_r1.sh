#!/bin/bash
# Run one R1 row (docs/maintainer/mistral5_nano-design.md §14.4) in WSL Ubuntu.
#
# usage: run_r1.sh SLICE_DIR OUT_DIR [r1_capture.py options...]
#   SLICE_DIR: one layout of a slice written by build_slices.py (served/ or exact/); it is copied to the WSL disk
#              first, since the fork reads it many times.
#   Examples:  run_r1.sh /mnt/e/slices/served /mnt/e/r1/R1-SB --ids /mnt/e/r1/spike-ids.json --kv-cache-dtype bfloat16
#              run_r1.sh /mnt/e/slices/exact  /mnt/e/r1/R1-EB --ids /mnt/e/r1/spike-ids.json --kv-cache-dtype bfloat16 --repeat
# R1_ROOT (default ~/nemochonk) holds the venv from install_r1.sh.
set -euo pipefail
SLICE=$1
OUT=$2
shift 2
ROOT=${R1_ROOT:-$HOME/nemochonk}
HERE=$(cd "$(dirname "$0")" && pwd)
LOCAL="$ROOT/slices/$(basename "$(dirname "$SLICE")")-$(basename "$SLICE")"
if [ ! -f "$LOCAL/consolidated.safetensors" ] || ! cmp -s "$SLICE/slice.json" "$LOCAL/slice.json"; then
  mkdir -p "$LOCAL"
  cp "$SLICE"/* "$LOCAL/"
fi
source "$ROOT/venv/bin/activate"
mkdir -p "$OUT"
printf '%q ' "$0" "$SLICE" "$OUT" "$@" > "$OUT/command.txt"
status=0
python "$HERE/r1_capture.py" "$LOCAL" "$OUT" "$@" > "$OUT/log.txt" 2>&1 || status=$?
echo "exit=$status" >> "$OUT/log.txt"
tail -40 "$OUT/log.txt"
exit $status
