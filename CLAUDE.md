# Notes for Claude

## Video part (`video/`)
- Read `video/STATUS.md` first: context, what is done, results on the dirtying team's videos, and the prioritised to-do list.
- The dirtying team's repo (`aviadhadad1234-hash/dirty-images`: videos, evaluators, the images team's fixer in `mask_repair/`) is expected cloned next to this one, at `../dirty-images`.
- Mark finished work in the research doc too: https://claude.ai/artifact/Xgzp7Pk75goe8yFobQ5FXq, tab "Tab 1", section "משימות לפי שלב".
- The user writes in Hebrew and wants short updates. Commit and push every change.
- Do not touch anything in a repo that is not ours (user, 2026-12-08): `../dirty-images` is read-only for us. No edits, commits, branches or pushes there, and no files written into it (outputs go under our `outputs/`; Python is kept from writing `__pycache__` there).
- Our scope is video restoration only. Dirty videos and masks belong to the dirtying team, metrics to the evaluation team, the single-image detector to the images team: do not build their parts.
- Tests: `.venv/bin/python -m pytest video/tests`.
- No ProPainter (user, 2026-12-08): its licence is non-commercial only. Nothing may depend on it.
- No model names in commit messages.
- When the state changes (new results, a fix, a finished to-do), update `video/STATUS.md` in the same commit.
