#!/usr/bin/env bash
# Run the six videos of the dirtying team with the images team's fixer as the fill stage
# (task 6 in video/STATUS.md), compare with OpenCV, and score them with the team's
# video evaluator. Run from anywhere: dirty-images is the repo our folder sits in, or a clone next to our repo.
#
#   video/scripts/run_fixer_compare.sh               # all versions, then the evaluator
#   VERSIONS="telea fixer" video/scripts/run_fixer_compare.sh
#   MASK_REPAIR_BACKEND=opencv video/scripts/run_fixer_compare.sh   # quick check, no weights
#   OUT=outputs/fixer_d1 EXTRA="--mask-dilate 1" VERSIONS="telea fixer" video/scripts/run_fixer_compare.sh
#                                                   # extra clean.py options for every run
#
# Versions (every one with the true mask, --lossless):
#   telea          copy from other frames + compute back, then OpenCV for the rest
#   fixer          the same, then the default images team fixer
#   fixer_only     the fixer alone on every frame (--method spatial), as a baseline
#   fixer_noalpha  watermark only: copy, then the fixer (it computes the watermark back itself)
# Controls, watermark only, not run unless named in VERSIONS:
#   telea_noalpha  copy, then OpenCV: what fixer_noalpha gains from the fixer and what from --no-alpha
#   fixer_inpaint  as fixer, but the watermark goes to the fixer as text: its LaMa without its unblend
#
# Writes video/outputs/fixer/<version>/<category>/<camera>/{cleaned.mp4,conf.npy,log.txt}, a line per
# run in video/outputs/fixer/summary.tsv, and the evaluator's report to video/outputs/fixer/eval/report.md.
set -euo pipefail

VIDEO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # our folder: clean.py, and outputs/ for the results
# dirty-images: the repo our folder sits in (once merged into it), else a clone next to our repo
if [ -z "${DIRTY:-}" ]; then
  DIRTY=$VIDEO/../../dirty-images
  [ -f "$VIDEO/../mask_repair/repair_pipeline.py" ] && DIRTY=$VIDEO/..
fi
if [ -z "${PY:-}" ]; then PY=.venv/bin/python; [ -x "$PY" ] || PY=$(command -v python3); fi
OUT=${OUT:-$VIDEO/outputs/fixer}
VERSIONS=${VERSIONS:-"telea fixer fixer_only fixer_noalpha"}
CATEGORIES=${CATEGORIES:-"text big watermark"}
CAMERAS=${CAMERAS:-"static moving"}
read -r -a extra <<< "${EXTRA:-}"  # extra clean.py options, the same for every run
export MASK_REPAIR_BACKEND=${MASK_REPAIR_BACKEND:-lama}
export PYTHONDONTWRITEBYTECODE=1  # write nothing into the dirtying team's repo

mkdir -p "$OUT"
[ -f "$OUT/summary.tsv" ] || printf 'version\tcategory\tcamera\tseconds\tsummary\tfixer\n' > "$OUT/summary.tsv"

for version in $VERSIONS; do
  for cam in $CAMERAS; do
    for cat in $CATEGORIES; do
      case $version in fixer_noalpha|telea_noalpha|fixer_inpaint) [ "$cat" != watermark ] && continue ;; esac
      src=$DIRTY/videos/$cat/$cam
      dst=$OUT/$version/$cat/$cam
      [ -f "$dst/cleaned.mp4" ] && { echo "skip $version $cat/$cam (done)"; continue; }
      mkdir -p "$dst"
      args=("$src/dirty.mp4" --mask "$src/mask.png" -o "$dst/cleaned.mp4" --lossless
            --save-confidence-raw "$dst/conf.npy" ${extra[@]+"${extra[@]}"})
      case $version in
        telea)         args+=(--fill telea) ;;
        fixer)         args+=(--category "$cat") ;;
        fixer_only)    args+=(--method spatial --category "$cat") ;;
        fixer_noalpha) args+=(--no-alpha --category "$cat") ;;
        telea_noalpha) args+=(--no-alpha --fill telea) ;;
        fixer_inpaint) args+=(--category text) ;;
        *) echo "unknown version $version" >&2; exit 2 ;;
      esac
      echo "== $version $cat/$cam"
      start=$(date +%s)
      "$PY" "$VIDEO/clean.py" "${args[@]}" 2>&1 | grep -v Warning | tee "$dst/log.txt"
      secs=$(( $(date +%s) - start ))
      line=$(grep '^masked pixels' "$dst/log.txt" | head -1 | cut -d'|' -f2-4 | tr -s ' ')
      fixer=$(grep "images team's fixer" "$dst/log.txt" | sed 's/^note: //' | head -1 || true)
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$version" "$cat" "$cam" "$secs" "$line" "$fixer" >> "$OUT/summary.tsv"
    done
  done
done

# score: the dirtying team's video evaluator, unchanged
methods=()
for version in $VERSIONS; do methods+=(--method "name=$version,cleaned=$(realpath "$OUT/$version")"); done
py=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")  # absolute, without leaving the venv
out=$(realpath "$OUT")
(cd "$DIRTY" && "$py" evaluate_video.py --videos videos --baselines "${methods[@]}" \
    --categories "$(echo $CATEGORIES | tr ' ' ,)" --out "$out/eval")
echo "report: $OUT/eval/report.md"
