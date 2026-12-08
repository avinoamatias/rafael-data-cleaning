#!/usr/bin/env bash
# The dirtying team's videos with changing subtitles (dirty-images/videos_subtitles: a true mask per
# frame), cleaned by us and scored by their video evaluator. Run from anywhere:
# dirty-images is the repo our folder sits in, or a clone next to our repo.
#
#   video/scripts/run_subtitles_compare.sh                      # all versions
#   VERSIONS="auto" EXTRA="--no-motion-detect" OUT=outputs/subs_nomd video/scripts/run_subtitles_compare.sh
#
# Versions:
#   auto      --captions temporal, no mask: our detection finds the subtitles, and fixed overlays
#             where the camera moves (motion-based detection, on with --captions)
#   gt        the true mask of every frame (--mask <video>/masks): only the cleaning is measured
# FILL (default telea) is the fill for what no frame shows; FILL=team uses the images team's fixer.
# Writes $OUT/<version>/{cleaned,masks}/text/<name>/..., and the evaluator's report to $OUT/eval/report.md.
set -euo pipefail

VIDEO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # our folder: clean.py, and outputs/ for the results
# dirty-images: the repo our folder sits in (once merged into it), else a clone next to our repo
if [ -z "${DIRTY:-}" ]; then
  DIRTY=$VIDEO/../../dirty-images
  [ -f "$VIDEO/../mask_repair/repair_pipeline.py" ] && DIRTY=$VIDEO/..
fi
if [ -z "${PY:-}" ]; then PY=.venv/bin/python; [ -x "$PY" ] || PY=$(command -v python3); fi
VIDEOS=${VIDEOS:-videos_subtitles}
OUT=${OUT:-$VIDEO/outputs/subtitles}
VERSIONS=${VERSIONS:-"auto gt"}
FILL=${FILL:-telea}
read -r -a extra <<< "${EXTRA:-}"
export PYTHONDONTWRITEBYTECODE=1  # write nothing into the dirtying team's repo

case $FILL in team) fill=(--category text) ;; *) fill=(--fill "$FILL") ;; esac

for version in $VERSIONS; do
  for src in "$DIRTY/$VIDEOS"/*/*/; do
    src=${src%/}; name=$(basename "$src"); cat=$(basename "$(dirname "$src")")
    dst=$OUT/$version
    [ -f "$dst/cleaned/$cat/$name/cleaned.mp4" ] && { echo "skip $version $cat/$name (done)"; continue; }
    mkdir -p "$dst/cleaned/$cat/$name" "$dst/masks/$cat/$name"
    tmp=$(mktemp -d)
    args=("$src/dirty.mp4" -o "$dst/cleaned/$cat/$name/cleaned.mp4" --lossless --save-mask "$tmp" "${fill[@]}"
          --save-confidence-raw "$dst/cleaned/$cat/$name/conf.npy")
    case $version in
      auto) args+=(--captions temporal) ;;
      gt)   args+=(--mask "$src/masks") ;;
      *) echo "unknown version $version" >&2; exit 2 ;;
    esac
    echo "== $version $cat/$name"
    "$PY" "$VIDEO/clean.py" "${args[@]}" ${extra[@]+"${extra[@]}"} 2>&1 | grep -v Warning \
        | tee "$dst/cleaned/$cat/$name/log.txt" | grep -E "motion-based|captions|shot cuts|^masked|done:" || true
    for f in "$tmp"/frame_*.png; do  # frame_00000.png -> mask_0000.png (the evaluator's names)
      i=$(basename "$f" .png); i=$((10#${i#frame_}))
      mv "$f" "$dst/masks/$cat/$name/$(printf 'mask_%04d.png' "$i")"
    done
    rmdir "$tmp"
  done
done

methods=()
for version in $VERSIONS; do
  d=$OUT/$version
  methods+=(--method "name=$version,masks=$(realpath "$d/masks"),cleaned=$(realpath "$d/cleaned")")
done
py=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")
out=$(realpath "$OUT")
(cd "$DIRTY" && "$py" evaluate_video.py --videos "$VIDEOS" --categories text --baselines "${methods[@]}" \
    --out "$out/eval")
echo "report: $OUT/eval/report.md"
