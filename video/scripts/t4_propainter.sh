#!/usr/bin/env bash
# The dirtying team's videos with ProPainter as the fill stage, on a GPU machine: time, peak GPU
# memory, and the score from the dirtying team's video evaluator (evaluate_video.py, the official one).
#
# Run from the root of rafael-data-cleaning, with dirty-images cloned next to it:
#
#   export PROPAINTER_DIR=/path/to/ProPainter     # setup: README.md, section ProPainter
#   bash video/scripts/t4_propainter.sh
#
# Options (environment variables):
#   CAMERAS="moving"                which videos: moving camera only by default ("static moving" for all)
#   CATEGORIES="text big watermark"
#   VIDEOS=../dirty-images/videos   where the videos are
#   OUT=outputs/t4                  where everything is written
#   PYTHON=.venv/bin/python         python with numpy + opencv (+ scipy, scikit-image for the score)
#   BASELINE=1                      also ProPainter alone (--method spatial), for comparison
#   EXTRA="--propainter-chunk 50"   more clean.py options, e.g. for a GPU with 8 GB or less
#   FILL=telea                      dry run without a GPU: checks the script, not ProPainter
#
# Send back: $OUT/summary.txt and $OUT/eval/report.md (small). The videos only if asked.
set -u

CAMERAS=${CAMERAS:-moving}
CATEGORIES=${CATEGORIES:-text big watermark}
VIDEOS=${VIDEOS:-../dirty-images/videos}
OUT=${OUT:-outputs/t4}
PYTHON=${PYTHON:-.venv/bin/python}
FILL=${FILL:-propainter}
BASELINE=${BASELINE:-0}
read -r -a extra <<< "${EXTRA:-}"

[ -f video/clean.py ] || { echo "run from the root of rafael-data-cleaning"; exit 2; }
case $PYTHON in */*) PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")";; esac  # the score runs elsewhere
[ -d "$VIDEOS/text/moving" ] || { echo "videos not found in $VIDEOS (set VIDEOS=...)"; exit 2; }
if [ "$FILL" = propainter ] && [ ! -f "${PROPAINTER_DIR:-}/inference_propainter.py" ]; then
  echo "set PROPAINTER_DIR to a clone of github.com/sczhou/ProPainter (README.md, section ProPainter)"; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1  # write nothing into the dirtying team's repo
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.txt"
{
  echo "# $(date '+%Y-%m-%d %H:%M')  fill=$FILL  cameras='$CAMERAS'  baseline=$BASELINE  extra='${EXTRA:-}'  commit $(git rev-parse --short HEAD 2>/dev/null)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "$PYTHON" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>/dev/null
} | tee -a "$SUMMARY"

run() {  # run NAME clean.py-arguments...: one video, with time and peak GPU memory
  local name=$1; shift
  local log="$OUT/logs/$name.log" gpu="$OUT/logs/$name.gpu.csv" monitor="" t0=$SECONDS status peak="n/a"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$gpu" &
    monitor=$!
  fi
  "$PYTHON" video/clean.py "$@" > "$log" 2>&1
  status=$?
  [ -n "$monitor" ] && kill "$monitor" 2>/dev/null && wait "$monitor" 2>/dev/null
  [ -s "$gpu" ] && peak="$(sort -n "$gpu" | tail -1) MiB"
  printf '%-24s exit %s  %5d s  peak GPU %s\n' "$name" "$status" $((SECONDS - t0)) "$peak" | tee -a "$SUMMARY"
  grep -E "^masked pixels|^note|rror|out of memory" "$log" | sed 's/^/    /' | tee -a "$SUMMARY"
}

# the evaluator's layout: <method>/<category>/<camera>/cleaned.mp4
for camera in $CAMERAS; do
  for category in $CATEGORIES; do
    D="$VIDEOS/$category/$camera"
    mkdir -p "$OUT/cascade/$category/$camera"
    run "${category}_${camera}" "$D/dirty.mp4" --mask "$D/mask.png" -o "$OUT/cascade/$category/$camera/cleaned.mp4" \
        --fill "$FILL" --lossless --save-confidence-raw "$OUT/cascade/$category/$camera/conf.npy" ${extra[@]+"${extra[@]}"}
    if [ "$BASELINE" = 1 ]; then
      mkdir -p "$OUT/alone/$category/$camera"
      run "${category}_${camera}_alone" "$D/dirty.mp4" --mask "$D/mask.png" -o "$OUT/alone/$category/$camera/cleaned.mp4" \
          --method spatial --fill "$FILL" --lossless ${extra[@]+"${extra[@]}"}
    fi
  done
done

# score: the dirtying team's video evaluator, unchanged, on the chosen videos only (links, nothing copied)
EVAL_DIR=$(cd "$VIDEOS/.." && pwd)
if [ -f "$EVAL_DIR/evaluate_video.py" ] && "$PYTHON" -c "import scipy, skimage" 2>/dev/null; then
  SEL="$OUT/eval/videos"
  rm -rf "$SEL"
  for camera in $CAMERAS; do
    for category in $CATEGORIES; do
      mkdir -p "$SEL/$category/$camera"  # a folder of file links: the evaluator does not follow a linked folder
      for f in "$(cd "$VIDEOS/$category/$camera" && pwd)"/*; do ln -s "$f" "$SEL/$category/$camera/"; done
    done
  done
  SEL=$(cd "$SEL" && pwd)
  E=$(cd "$OUT/eval" && pwd)
  methods=(--method "name=cascade_$FILL,cleaned=$(cd "$OUT/cascade" && pwd)")
  [ "$BASELINE" = 1 ] && methods+=(--method "name=${FILL}_alone,cleaned=$(cd "$OUT/alone" && pwd)")
  categories=$(echo $CATEGORIES | tr ' ' ,)
  (cd "$EVAL_DIR" && "$PYTHON" evaluate_video.py --videos "$SEL" --baselines "${methods[@]}" \
      --categories "$categories" --out "$E" > "$E/eval.log" 2>&1) \
    && echo "score: $E/report.md" | tee -a "$SUMMARY" \
    || echo "score failed: see $E/eval.log" | tee -a "$SUMMARY"
else
  echo "no score: needs $EVAL_DIR/evaluate_video.py and scipy + scikit-image in $PYTHON" | tee -a "$SUMMARY"
fi
echo "done. Send back $SUMMARY and $OUT/eval/report.md"
