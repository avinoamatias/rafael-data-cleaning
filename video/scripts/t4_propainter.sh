#!/usr/bin/env bash
# The six videos of the dirtying team with ProPainter as the fill stage, on the team's T4:
# time, peak GPU memory, and the score from the dirtying team's evaluate.py (unchanged).
#
# Run from the root of rafael-data-cleaning, with dirty-images cloned next to it:
#
#   export PROPAINTER_DIR=/path/to/ProPainter     # setup: README.md, section ProPainter
#   bash video/scripts/t4_propainter.sh
#
# Options (environment variables):
#   VIDEOS=../dirty-images/videos   where the six videos are
#   OUT=outputs/t4                  where everything is written
#   PYTHON=.venv/bin/python         python with numpy + opencv (+ scipy, scikit-image for the score)
#   BASELINE=1                      also ProPainter alone (--method spatial), for comparison
#   EXTRA="--propainter-max-pixels 300000"   more clean.py options, e.g. after running out of memory
#   FILL=telea                      dry run without a GPU: checks the script, not ProPainter
#
# Send back: $OUT/summary.txt and $OUT/eval/report_*/report.md (small). The videos only if asked.
set -u

VIDEOS=${VIDEOS:-../dirty-images/videos}
OUT=${OUT:-outputs/t4}
PYTHON=${PYTHON:-.venv/bin/python}
FILL=${FILL:-propainter}
BASELINE=${BASELINE:-0}
EXTRA=${EXTRA:-}

[ -f video/clean.py ] || { echo "run from the root of rafael-data-cleaning"; exit 2; }
case $PYTHON in */*) PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")";; esac  # the score runs elsewhere
[ -d "$VIDEOS/text/static" ] || { echo "videos not found in $VIDEOS (set VIDEOS=...)"; exit 2; }
if [ "$FILL" = propainter ] && [ ! -f "${PROPAINTER_DIR:-}/inference_propainter.py" ]; then
  echo "set PROPAINTER_DIR to a clone of github.com/sczhou/ProPainter (README.md, section ProPainter)"; exit 2
fi
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.txt"
{
  echo "# $(date '+%Y-%m-%d %H:%M')  fill=$FILL  baseline=$BASELINE  extra='$EXTRA'  commit $(git rev-parse --short HEAD 2>/dev/null)"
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

for camera in static moving; do  # static first: there ProPainter fills everything
  for category in text watermark big; do
    D="$VIDEOS/$category/$camera"
    run "${category}_${camera}" "$D/dirty.mp4" --mask "$D/mask.png" -o "$OUT/cascade/${category}_${camera}.mp4" \
        --fill "$FILL" --lossless --save-confidence-raw "$OUT/cascade/${category}_${camera}_conf.npy" $EXTRA
    if [ "$BASELINE" = 1 ]; then
      run "${category}_${camera}_alone" "$D/dirty.mp4" --mask "$D/mask.png" -o "$OUT/alone/${category}_${camera}.mp4" \
          --method spatial --fill "$FILL" --lossless $EXTRA
    fi
  done
done

# Score every 10th frame with the dirtying team's evaluator, as in video/STATUS.md (task 1)
EVAL_DIR=$(cd "$VIDEOS/.." && pwd)
if [ -f "$EVAL_DIR/evaluate.py" ] && "$PYTHON" -c "import scipy, skimage" 2>/dev/null; then
  E=$(mkdir -p "$OUT/eval" && cd "$OUT/eval" && pwd)
  cleaned=(--cleaned "ours_$FILL=$OUT/cascade")
  [ "$BASELINE" = 1 ] && cleaned+=(--cleaned "${FILL}_alone=$OUT/alone")
  "$PYTHON" video/scripts/export_for_eval.py --videos "$VIDEOS" --every 10 "${cleaned[@]}" --out "$E" > "$OUT/logs/export.log" 2>&1
  for camera in static moving; do
    methods=(--method "name=ours_$FILL,cleaned=$E/$camera/ours_$FILL/cleaned")
    [ "$BASELINE" = 1 ] && methods+=(--method "name=${FILL}_alone,cleaned=$E/$camera/${FILL}_alone/cleaned")
    (cd "$EVAL_DIR" && "$PYTHON" evaluate.py --dataset "$E/$camera/dataset" --baselines "${methods[@]}" \
        --out "$E/report_$camera" > "$E/report_$camera.log" 2>&1) \
      && echo "score ($camera): $E/report_$camera/report.md" | tee -a "$SUMMARY" \
      || echo "score ($camera) failed: see $E/report_$camera.log" | tee -a "$SUMMARY"
  done
else
  echo "no score: needs $EVAL_DIR/evaluate.py and scipy + scikit-image in $PYTHON" | tee -a "$SUMMARY"
fi
echo "done. Send back $SUMMARY and $OUT/eval/report_*/report.md"
