# משימות לחלוקה: כל אחת לאדם, מחשב או צ'אט אחר

**איך מחלקים:**
- כל משימה עומדת לבד. היא נוגעת בקבצים אחרים, וכותבת את התוצאות לקובץ משלה ב-`results/`. לכן אפשר להריץ את כולן במקביל, בלי התנגשויות.
- את `STATUS.md` מעדכן רק מי שמאחד את התוצאות בסוף, ולא כל משימה לחוד.
- **איפה עובדים:** אחרי שה-PR של המיזוג (`merge_into_dirty_images.md`) נכנס, עובדים ב-dirty-images, בתיקייה `video_repair/`. לפני כן עובדים ב-rafael-data-cleaning, בתיקייה `video/`. הפרומפטים כתובים עם `video_repair/`.
- **כל משימה רצה על כל מחשב** עם Python. מספיקים 4 ליבות CPU, ו-GPU לא חובה. ב-GPU של Modal מריצים `video_repair/modal_clean.py`, וכל אדם צריך טוקן משלו (`modal setup`).
- מדליקים צ'אט חדש של Claude Code על המאגר ומדביקים את הבלוק של המשימה.

הכללים בכל המשימות:
- נוגעים רק ב-`video_repair/`.
- בלי ProPainter.
- לא מכניסים למאגר סרטונים, משקלות או פלטים.
- המדד הוא `evaluate_video.py`, ושום דבר לא משתנה בו.
- כל משימה נגמרת ב-PR ולא בדחיפה ל-main.

---

## 1. מצלמה עומדת: בלוק וסימן מים מתחת לקו הבסיס

```
Read video_repair/STATUS.md (top section). On the dirtying team's static-camera videos our cleaning is below the
baseline in two cases: big/static 74.2 vs 76.5 and watermark/static 77.7 vs 82.9 (official evaluate_video.py,
true mask). With a static camera nothing can be copied from other frames, so this is the fill alone.
Goal: the best default fill settings per category for a static camera, chosen by the official score only.
Try, on the three static videos: mask width (--mask-dilate 0/1/2), --fill team vs --fill telea, and the images
team's fixer switches (MASK_REPAIR_OPTIONS). Run with video_repair/scripts/run_fixer_compare.sh
(OUT=video_repair/outputs/<name> CAMERAS=static EXTRA="..." VERSIONS="fixer telea"). Earlier numbers are in
video_repair/STATUS.md ("רוחב המסכה"). Then make the winner the default for a static camera in clean.py (per
category if they differ), without changing the moving-camera results (re-run the moving videos to show it).
Write the table and the decision to video_repair/results/static_fill.md. Tests: python -m pytest video_repair/tests.
Only touch video_repair/. No ProPainter. Open a PR; do not edit STATUS.md.
```

## 2. כתוביות בתוך קופסה חצי שקופה, במצלמה עומדת

```
Read video_repair/STATUS.md (task 9 and "מה עוד פתוח"). Captions drawn on a semi-transparent box: our temporal
cues find the letters but not the box, so the box stays. Goal: mark the box too, automatically, in
video_repair/vclean/captions.py (no OCR or text detector of our own; temporal cues and image cues only), and
send it to the images team's fixer as class 4 (translucent) if that scores better than as text. Measure with
video_repair/scripts/run_subtitles_compare.sh on the dirtying team's videos_subtitles (those with a box) and
make sure the others do not get worse. Write results to video_repair/results/boxed_captions.md. Add tests.
Only touch video_repair/. No ProPainter. Open a PR; do not edit STATUS.md.
```

## 3. תג שם / כותרת תחתונה במצלמה עומדת

```
Read video_repair/STATUS.md ("מה עוד פתוח"). In the user's video 2 a name tag (lower third) shows for a few
seconds per speaker with a static camera; the motion test cannot see it (no camera motion) and the caption cues
look for text that switches every moment. Goal: find such tags automatically from temporal cues: a block that
appears at once, stays still for seconds and disappears at once, while the scene around it keeps its look.
Build it as a new module video_repair/vclean/lowerthird.py, used by clean.py with --captions (off switch:
--no-lower-thirds), with tests on synthetic clips. The images team's type-4 U-Net (vclean/team_detector.py:
translucent) finds the tag but also big wall areas: you may use it only together with the temporal cue.
Check on the dirtying team's videos that nothing new is masked there (run_auto_compare.sh). The user's videos are
not in the repo (ask the user for them). Write results to video_repair/results/lower_thirds.md.
Only touch video_repair/. No ProPainter. Open a PR; do not edit STATUS.md.
```

## 4. בדיקה בעין של שני הסרטונים של המשתמש עם הקוד הסופי

```
Read video_repair/STATUS.md. Run the final code on the user's two videos (ask the user for videoplayback.mp4 and
videoplayback_1.mp4; they are not in the repo) on a GPU via video_repair/modal_clean.py, or on CPU:
  python video_repair/clean.py <video> --captions temporal --category text -o out.mp4 --save-confidence-raw conf.npy
Make review videos with video_repair/scripts/captions_review.py (before | after | confidence map), watch them and
list every visible defect with its time (ghost letters, patches on moving people, a missed tag, flicker).
Send the review videos to the user. Write the list, with frame numbers and a one-line cause for each defect, to
video_repair/results/user_videos_review.md. Do not change code in this task. Open a PR; do not edit STATUS.md.
```

## 5. הרשתות המאומנות של צוות התמונות כגלאי (כשהמשקלות יפורסמו)

```
Read video_repair/vclean/team_detector.py and video_repair/STATUS.md (top section). The images team trained text
(type2) and watermark U-Nets; their weights are not published yet (GitHub release type2-type3-weights-20261208 has
no files). Ask the user to get them from the images team, put them in checkpoints/<name>/best.pt (ignored by git),
and set DIRTY_CHECKPOINTS. Then measure, with the official evaluator:
  - videos_subtitles: --captions detector --detector vclean.team_detector:type2 vs --captions temporal
    (run_subtitles_compare.sh with EXTRA)
  - the six videos without a mask: --detector vclean.team_detector:<text|watermark> vs motion detection only
    (run_auto_compare.sh with NAME/EXTRA)
Adopt a detector as a default only where it scores higher. Write results to video_repair/results/team_unets.md.
Only touch video_repair/. Open a PR; do not edit STATUS.md.
```

## 6. מהירות על GPU לסרטונים ארוכים (עדיפות נמוכה: לרפאל חשובה איכות)

```
Read video_repair/STATUS.md ("GPU ב-Modal"). On a T4 the user's 64 s video takes 390 s (align 49 s, copying 164 s,
fill 63 s), and copying runs on the CPU. Goal: make it faster without changing the output: the official scores
and a pixel diff on the six videos must stay the same. Profile first (video_repair/vclean/restore.py
temporal_fill). Write the timings before and after to video_repair/results/speed.md.
Only touch video_repair/. Open a PR; do not edit STATUS.md.
```
