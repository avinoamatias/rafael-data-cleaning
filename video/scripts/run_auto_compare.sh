#!/usr/bin/env bash
# The automatic path (no --mask: our own detection finds the dirt) on the six videos of the
# dirtying team, scored by their video evaluator on both the masks and the cleaned video.
# Run from anywhere: dirty-images is the repo our folder sits in, or a clone next to our repo.
#
#   video/scripts/run_auto_compare.sh                         # video/outputs/auto_compare/<name>/...
#   NAME=gated EXTRA="--captions temporal" video/scripts/run_auto_compare.sh
#
# Every run: --fill telea (detection is what is measured), --lossless, the masks written in the
# evaluator's per-frame format (<cat>/<cam>/mask_0000.png ...). Several NAMEs are scored together.
set -euo pipefail

VIDEO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # our folder: clean.py, and outputs/ for the results
# dirty-images: the repo our folder sits in (once merged into it), else a clone next to our repo
if [ -z "${DIRTY:-}" ]; then
  DIRTY=$VIDEO/../../dirty-images
  [ -f "$VIDEO/../mask_repair/repair_pipeline.py" ] && DIRTY=$VIDEO/..
fi
if [ -z "${PY:-}" ]; then PY=.venv/bin/python; [ -x "$PY" ] || PY=$(command -v python3); fi
OUT=${OUT:-$VIDEO/outputs/auto_compare}
NAME=${NAME:-auto}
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
    "$PY" "$VIDEO/clean.py" "$DIRTY/videos/$cat/$cam/dirty.mp4" -o "$dst/cleaned/$cat/$cam/cleaned.mp4" \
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
