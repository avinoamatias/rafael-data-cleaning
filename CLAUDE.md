# Notes for Claude

## Video part (`video/`)
- Read `video/STATUS.md` first: context, what is done, results on the dirtying team's videos, and the prioritised to-do list.
- Our scope is video restoration only. Dirty videos and masks belong to the dirtying team, metrics to the evaluation team, the single-image detector to the images team: do not build their parts.
- Tests: `.venv/bin/python -m pytest video/tests` (set `PROPAINTER_DIR` / `PROPAINTER_PYTHON` to include the ProPainter test).
- No model names in commit messages.
- When the state changes (new results, a fix, a finished to-do), update `video/STATUS.md` in the same commit.
