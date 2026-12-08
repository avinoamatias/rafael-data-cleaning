#!/usr/bin/env bash
# The automatic path (no --mask: our own detection finds the dirt) on the six videos of the
# dirtying team, scored by their video evaluator on both the masks and the cleaned video.
# Run from the repo root, with dirty-images cloned next to it.
#
#   video/scripts/run_auto_compare.sh                         # outputs/auto_compare/<name>/...
#   NAME=gated EXTRA="--captions temporal" video/scripts/run_auto_compare.sh
#
# Every run: --fill telea (detection is what is measured), --lossless, the masks written in the
# evaluator's per-frame format (<cat>/<cam>/mask_0000.png ...). Several NAMEs are scored together.
set -euo pipefail

DIRTY=${DIRTY:-../dirty-images}
OUT=${OUT:-outputs/auto_compare}
NAME=${NAME:-auto}
PY=${PY:-.venv/bin/python}
CATEGORIES=${CATEGORIES:-"text big watermark"}
CAMERAS=${CAMERAS:-"static moving"}
read -r -a extra <<< "${EXTRA:-}"
export PYTHONDONTWRITEBYTECODE=1  # write nothing into the dirtying team's repo

for cam in $CAMERAS; do
  for cat in $CATEGORIES; do
    dst=$OUT/$NAME
    [ -f "$dst/cleaned/$cat/$cam/cleaned.mp4" ] && { echo "skip $NAME $cat/$cam (done)"; continue; }
    mkdir -p "$dst/cleaned/$cat/$cam" "$dst/masks/$cat/$cam"
    tmp=$(mktemp -d)
    echo "== $NAME $cat/$cam"
    "$PY" video/clean.py "$DIRTY/videos/$cat/$cam/dirty.mp4" -o "$dst/cleaned/$cat/$cam/cleaned.mp4" \
        --lossless --fill telea --save-mask "$tmp" ${extra[@]+"${extra[@]}"} 2>&1 | grep -v Warning \
        | tee "$dst/cleaned/$cat/$cam/log.txt" | grep -E "motion-based|captions|^masked|done:" || true
    # frame_00000.png -> mask_0000.png (the evaluator's per-frame names)
    for f in "$tmp"/frame_*.png; do
      i=$(basename "$f" .png); i=$((10#${i#frame_}))
      mv "$f" "$dst/masks/$cat/$cam/$(printf 'mask_%04d.png' "$i")"
    done
    rmdir "$tmp"
  done
done

methods=()
for d in "$OUT"/*/; do
  n=$(basename "$d")
  methods+=(--method "name=$n,masks=$(realpath "$d/masks"),cleaned=$(realpath "$d/cleaned")")
done
py=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")
out=$(realpath "$OUT")
(cd "$DIRTY" && "$py" evaluate_video.py --videos videos "${methods[@]}" \
    --categories "$(echo $CATEGORIES | tr ' ' ,)" --out "$out/eval")
echo "report: $OUT/eval/report.md"
