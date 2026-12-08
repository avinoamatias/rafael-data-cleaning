# פרומפט: מיזוג עבודת הווידאו לתוך dirty-images

**למשתמש (לא חלק מהפרומפט):** פותחים צ'אט חדש ב-Claude Code על המאגר `aviadhadad1234-hash/dirty-images` ומדביקים את כל מה שבין שני הקווים. הצ'אט:
- מכניס את כל העבודה שלנו כתיקייה חדשה `video_repair/`, עם ההיסטוריה;
- לא משנה שום קובץ קיים של אחרים, ובודק את זה;
- פותח PR ולא ממזג אותו. את ה-PR ממזגים עם "Create a merge commit", כדי שההיסטוריה תישמר.

---

Bring the video team's work into this repository (`aviadhadad1234-hash/dirty-images`, now the main repo) as a new folder `video_repair/`, with its git history, and open a pull request. The work comes from `avinoamatias/rafael-data-cleaning`, branch `claude/beautiful-mccarthy-l8wam2` (all its other branches are already contained in it). Its folder `video/` becomes `video_repair/` here.

## Hard rules (the user's)
1. **Do not change anything that belongs to other people.** Only add files under `video_repair/`. Do not edit, move, rename or delete any existing file or folder of this repo: not the root README.md, .gitignore, requirements.txt, tests, notebooks, webapp/, mask_repair/, evaluation/, videos/, or anything else. If something outside `video_repair/` seems to need a change, do not make it. Write it in the PR description as a suggestion to its owners, and tell the user.
2. Do not push to `main`, do not force-push, do not merge the PR. Push only the branch this session tells you to use.
3. Do not change `avinoamatias/rafael-data-cleaning`: read it, do not push to it.
4. No ProPainter: its licence is non-commercial only, and nothing may depend on it.
5. Never commit videos, model weights, outputs or caches (`*.mp4`, `*.pt`, `outputs/`, `checkpoints/`, `__pycache__/`).
6. No model names in commit messages.
7. The user writes Hebrew and wants short updates.

## 1. Both repositories
- Attach ours with `add_repo` (owner `avinoamatias`, repo `rafael-data-cleaning`, read access). Clone it next to this repo and check out the branch:
  ```bash
  git clone https://github.com/avinoamatias/rafael-data-cleaning ../rafael-data-cleaning
  git -C ../rafael-data-cleaning checkout claude/beautiful-mccarthy-l8wam2
  git -C ../rafael-data-cleaning log --oneline -1    # write this SHA down: it goes into the commit and the PR
  ```
- Here: `git fetch origin main`, and start this session's branch from `origin/main`. `git status` must be clean.

## 2. Add our folder with its history (one merge commit)
This keeps our original commits, with the same SHAs: `video_repair/STATUS.md` refers to some of them by SHA.
```bash
git fetch ../rafael-data-cleaning claude/beautiful-mccarthy-l8wam2
git merge -s ours --no-commit --allow-unrelated-histories FETCH_HEAD
git read-tree --prefix=video_repair/ -u FETCH_HEAD:video
git commit -m "Add the video team's repair code as video_repair/ (rafael-data-cleaning <SHA>, with its history)"
```
`-s ours` keeps this repo's files exactly as they are. `read-tree` adds only our `video/` folder, as `video_repair/`. Our root README.md, CLAUDE.md and .gitignore are not brought in: step 3 writes their versions for this folder.

## 3. Adapt the folder to its new place (a second commit, only under `video_repair/`)
The code already finds everything by itself. The images team's fixer is the `mask_repair/` of the repo our folder sits in. The scripts locate `clean.py` from their own path and write under `video_repair/outputs/`. Only the text needs changing.

a. **Paths in the text.** `video/` meant our folder, so it is now `video_repair/`. Rewrite them in .md, .py and .sh files. Leave out `prompts/` and `results/` (records, kept as written) and the Colab notebook (it clones our old repo, which stays public).
   ```bash
   cd video_repair
   grep -rlP '(?<![\w/.-])video/' --include='*.md' --include='*.py' --include='*.sh' . \
     | grep -v -e '^./prompts/' -e '^./results/' \
     | xargs perl -pi -e 's{(?<![\w/.-])video/}{video_repair/}g'
   cd ..
   grep -rnP '(?<![\w/.-])video/' video_repair --include='*.md' --include='*.py' --include='*.sh' | grep -v -e prompts/ -e results/
   ```
   The last command must print nothing. Then read `git diff` and check each changed line: every changed `video/` is our folder, and `videos/` (the dirtying team's data) is untouched.

b. **`video_repair/.gitignore`** (new; it applies only inside our folder):
   ```
   # the video team's local files; this file covers video_repair/ only
   outputs/
   checkpoints/
   .venv/
   venv/
   data/
   .ipynb_checkpoints/
   *.mp4
   *.avi
   *.mov
   *.mkv
   *.pt
   *.pth
   *.ckpt
   .env
   ```

c. **`video_repair/CLAUDE.md`** (new, exactly this):
   ```markdown
   # Notes for Claude: video_repair/ (the video team's folder)

   - This folder is the video team's part of dirty-images: removing overlays from video (copying real pixels from other frames, computing semi-transparent marks back, and the images team's fixer for the rest). It moved here from avinoamatias/rafael-data-cleaning on 2026-12-08, with its history.
   - Read `video_repair/STATUS.md` first: context, what is done, the results and the to-do list. Older entries say `../dirty-images/...` (from when it was a separate repo): that is now this repo's root.
   - **Only `video_repair/` is ours.** Everything else in this repo belongs to other teams: the dirty videos and masks belong to the dirtying team, `evaluate_video.py` and the metrics to the evaluation team, and `mask_repair/` and the single-image detectors to the images team. Do not edit, move or delete anything outside `video_repair/`, including the root README.md, .gitignore, requirements.txt and tests. If something there must change, tell the user, so its owners can do it.
   - Our scope is video restoration only. Do not build the other teams' parts; use them (the fixer: `vclean/mask_repair_fill.py`; their trained detectors: `vclean/team_detector.py`).
   - Outputs go under `video_repair/outputs/` (ignored). Never commit videos, weights or outputs.
   - No ProPainter (user, 2026-12-08): its licence is non-commercial only. Nothing may depend on it.
   - Tests, from the repo root: `python -m pytest video_repair/tests`.
   - Mark finished work in the research doc too: https://claude.ai/artifact/Xgzp7Pk75goe8yFobQ5FXq, tab "Tab 1", section "משימות לפי שלב".
   - The user writes in Hebrew and wants short updates. Commit and push every change, to the branch the session names. Never push to main.
   - No model names in commit messages.
   - When the state changes (new results, a fix, a finished to-do), update `video_repair/STATUS.md` in the same commit.
   ```

d. **`video_repair/STATUS.md`**: add this paragraph right after the line that starts with `עודכן:`. Fill in the PR number once the PR exists (step 5), in the same branch:
   ```markdown
   **8/12: הועבר ל-dirty-images.** התיקייה הזאת (`video_repair/`) הועברה מ-`avinoamatias/rafael-data-cleaning`, יחד עם ההיסטוריה שלה (PR #<n>). מעכשיו עובדים כאן. איפה שכתוב למטה `../dirty-images/...`, הכוונה לשורש המאגר הזה. רק `video_repair/` שלנו, ובשאר המאגר לא נוגעים.
   ```

e. Commit: `video_repair: paths, .gitignore and notes for its place in dirty-images`.

## 4. Checks (all of them, before pushing)
```bash
# 1. only additions, only under video_repair/ (must print nothing)
git diff --name-status origin/main...HEAD | grep -vP '^A\tvideo_repair/'
# 2. no file of theirs differs (must print nothing)
git diff --stat origin/main HEAD -- . ':(exclude)video_repair'
# 3. nothing big or binary added (expect only .md .py .sh .txt .ipynb .gitignore, all well under 1 MB)
git diff --name-only origin/main...HEAD | sed 's/.*\.//' | sort | uniq -c
find video_repair -type f -size +1M
```
- Install, then run our tests from the repo root:
  ```bash
  pip install -r requirements.txt
  PYTHONDONTWRITEBYTECODE=1 python -m pytest -q video_repair/tests
  ```
  All must pass. Here the fixer test runs too, because `mask_repair/` is in the same repo. If installing torch is too slow, install `numpy opencv-python-headless scipy scikit-image pytest` instead: then the U-Net test is skipped, which is fine.
- Their test collection must not break:
  ```bash
  python -m pytest -q --collect-only -p no:cacheprovider 2>&1 | tail -3
  ```
  Compare this with the same command on `origin/main` (`git stash` is not needed: use `git worktree add /tmp/main origin/main`, run it there, then `git worktree remove /tmp/main`). It must show the same errors as main and no new ones, plus our tests.
- One real clip, end to end, from the root:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 MASK_REPAIR_BACKEND=opencv python video_repair/clean.py videos/text/moving/dirty.mp4 \
      --mask videos/text/moving/mask.png -o video_repair/outputs/check/cleaned.mp4
  ```
  It must end with `done:`. Then `git status --short` must show nothing new outside `video_repair/` (outputs are ignored).

## 5. Push and open the PR
- Push this session's branch.
- Open the PR to `main` with `gh api repos/aviadhadad1234-hash/dirty-images/pulls -f title=... -f head=<branch> -f base=main -f body=...`. Do not merge it.
  - Title: `שחזור וידאו: עבודת צוות הווידאו בתיקייה video_repair/`
  - Body (Hebrew, short):
    - What it is: removing overlays from video. Real pixels are copied from other frames, semi-transparent marks are computed back, and the images team's fixer fills the rest. Captions that change every moment and fixed tags are removed with no mask. It is scored with `evaluate_video.py`.
    - Where it comes from: `avinoamatias/rafael-data-cleaning` at <SHA>, with its history.
    - **No existing file changed.** Paste the output of check 1 and check 2 (empty), and the test results.
    - **Merge with "Create a merge commit", not squash.** Squash would drop the original commits that `video_repair/STATUS.md` refers to by SHA.
    - Suggestions for owners, not made here: a line in the root README pointing to `video_repair/README.md`.
  - End the body with the attribution line the session tells you to use.
- Put the PR number into `video_repair/STATUS.md` (step 3d) and push again.
- Tell the user in Hebrew, in two or three lines: the PR link, that no file of others changed (with the checks), and that what is left is the owners' approval and a merge commit.
