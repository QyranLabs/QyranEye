# QyranEye — notes for Claude

Finds people who fall and stay down in recorded drone video (FIMI X8 SE, 5–20 m). Student project, team QyranLabs
(Yertugan, Zhangir, Nadir): Conrad Challenge, Innovation Stage (official deadline 7 Jan 2027, 11:59 pm Central Time =
8 Jan 10:59 in Kazakhstan; team target 5 Jan; checklist `docs/conrad/README.md`), INFOMATRIX-ASIA 2027 (AI Solutions;
registration for Kazakhstan teams until 31 Jan 2027, 23:59 Astana; final 25–27 Mar 2027 in Astana), Venture KZ.
Repo: github.com/QyranLabs/QyranEye, branch `main` (teammates push there too: `web/`, `site/`, `docs/infomatrix/`).
This file is also read by Claude Desktop (chat, no shell): keep it the single up-to-date summary.

## Rules
- Answer in **Russian**, short and simple; the user has a small usage limit. Honest numbers only.
- Don't change `fall_logic.py` or `config.yaml` behaviour without the user's OK. Don't commit/push unless asked.
- Long runs: laptop must be plugged in (`pmset -g batt`); don't overheat it. Disk is nearly full (~9 GB free).
- Don't read README.md (40 KB, for people) unless needed; this file is the map.

## Map
- `main.py` → `video_pipeline.py` (detector, BoT-SORT tracker, keypoints on crops for people ≥ 80 px, video + CSV)
  → `fall_logic.py` (`FallMonitor`: view oblique/nadir, pose zone UP/MID/DOWN from box shape + torso angle,
  state machine UP → FALL? → FALL alarm after `lying_alarm_s` 4 s; LYING = lay down slowly; CHECK = lay down (fast or slowly) and still 8 s with no FALL alarm (`lying_check_s`, since 10 Dec 2026; was 10 s; a FALL alarm has priority), or FALL? still 10 s without an alarm (`still_check_s`), or FALL? seen in fragments 10 s (`partly`), or lost after lying ≥ 2 s (`lost`); top-down (nadir) FALL becomes CHECK `nadir` — `nadir_fall_as_check: true`, on since 8 Dec 2026).
- `config.yaml` — all thresholds. Default detector `yolo26s.pt`. Fine-tuned detector `runs/detect/det_zoom/weights/best.pt`
  is NOT switched on (finds more people, but no more falls and confuses lie-down with fall more often);
  test configs in `eval_results/det_ft/config_*.yaml` (assist variant = candidate).
  Colab retrain (10 Dec 2026, `research/train_aerial_colab.py`: Okutama + SARD, split by video, T4, 37 epochs) →
  `runs/detect/aerial_colab/weights/best.pt`: people found on Okutama test 94 % (base 80 %, det_zoom 93 %) — same as
  det_zoom, so not switched on. Retrain only when new data exists (own footage with boxes, Archangel).
- Outputs: `results/<name>_fall.mp4`, `_events.csv`, `_checks.csv` (box in source px, `src_w/src_h`).
  `tools/operator_page.py` → `results/operator.html` (operator screen); a copy with 2 clips is in `demo/operator/`.
- `web/app.py` — Flask web demo (upload a video, see alarms); calls the same `process_video()`.
  `site/` — public English site, copied from https://qyraneye.space on 18 Dec 2026 (Yertugan's version; the old Russian
  page is in git history). Pushes to `main` deploy `site/` to the Cloudflare Pages project `conrad-qyraneye` (*.pages.dev);
  the domain qyraneye.space is a separate direct-upload Pages project, `qyraneye-site`, so after changing `site/` re-upload it there too: `npx wrangler pages deploy site --project-name qyraneye-site --branch main`. `docs/infomatrix/` — Infomatrix PDF (built from the HTML with Chrome headless
  `--print-to-pdf --no-pdf-header-footer`; 10 pages: cover, 7 counted, 2 appendix pages; Appendix C = Rule 11.4,
  shown at Venture Startup Battle 2026) and `submission.md` (form texts).
- Pose neural net (classifier/hybrid) was removed Dec 2026 (lost to geometry); it's in git history. Infomatrix doc
  describes it as "tried and removed" (fixed 9 Dec 2026). The product's neural nets: YOLO26s detector + YOLO26n-pose.

## Checks (run after any logic change; all fast, no detector)
- `.venv/bin/python tests/test_fall_logic.py` — 60 scenarios; known failures N4 and SIT3 (sitting, legs out, no keypoints → FALL).
- `.venv/bin/python eval/report.py` (+ `--inputs eval_results/inputs_assist`) — 84 real clips from recorded inputs:
  must be 0 false alarms and the snow fall alarm at ~21 s (CHECK: 4 still + 2 lost). With `inputs_assist` (old
  recording, fine-tuned detector) there is 1 false alarm (2.1.4 #43, 11.2 s) — already there before the Dec 2026 audit.
- `.venv/bin/python eval/synthetic_falls.py config.yaml eval_results/syn_old` — OmniFall synthetic (AI-generated):
  oblique flagged falls 32/90, lie_down 10/84. `eval/probe_fall_signals.py` logs fall-vs-lie signals.
- `.venv/bin/python eval/web_check.py` — 17 web clips (YouTube CCTV/doorbell falls, Pexels drone-from-above lying/sitting),
  expectations fixed in `eval/sets/web.csv` before first run; measurement only. Dec 2026: 13/16 as expected
  (misses: fainting collapse = slow → LYING; collapse from crouch lost by detector; FALL on already-lying person after ID hand-over). `eval/gmdcsa_probe.py` — real indoor
  falls (GMDCSA-24): fall vs lie_down speeds overlap (1.02 vs 1.14 heights/s), holdout subjects 2,3 untouched.
- Own footage: `fimi/videos/oblique/` + `fimi/labels.csv` → `tools/check_footage.py` → `main.py ... --view oblique` → `eval/fall_recall.py`.
  Plan: `docs/shooting_plan.md` (section 0 = phone from a balcony).
- `demo/examples/*.mp4` are annotated outputs, not sources; sources are in `test_videos/`.

## State (Dec 2026)
- Only ONE real fall exists (snow clip). No real accuracy claim possible → user must film (phone/balcony, then FIMI).
- Fall vs fast deliberate lie-down: not separable on synthetic data (tried keypoint-speed fallback, box-top speed).
- Nadir (top-down): standing vs lying not separable by box shape.
- Blender bench (`tools/blender_batch.py` → `datasets/blender/`, 30 clips, 8 Dec 2026): falls 9/18 alarms (oblique 9/15, nadir 0/3).
  Misses: lying along the camera's line of sight looks MID/UP (at 45° its box equals a standing one — geometry limit);
  keypoints lost just before "lay down" → fall speed from walking frames → judged "lay down" (not an ID change). Replay without detector:
  `eval/dump_pose_feats.py` → `eval/replay_feats.py`. Tried and rejected: lying classifier (`eval/train_lie_clf.py`, not
  better than the rule) and a "long MID = fall" rule (4 false alarms on real Okutama). Notes: `_audit/blender_run_2026-12-08.md`.
  Option `fall_speed_stale_s` (off, 0.0): keypoints lost before "lay down" → judge by transition time. Blender 9→11/18,
  +1 false (kneel-sit); real 84 clips unchanged. Decide on own footage.
- Top-down 90° (nadir), 9 Dec 2026 analysis: stop tuning it. From above a standing person and a lying one (limbs spread)
  give the same box, the fall itself moves toward the camera, the detector finds only ~62 % of people from above, and
  search flights film tilted anyway (wider view). Keep the current behaviour (nadir FALL → CHECK only, no alarm), say
  in docs "works best tilted 30–60°; straight down gives only CHECK hints". User agreed: shooting plan has no top-down
  roll; roll 4 is now 8 m at 30°, so all 60 falls are tilted and the test set has 40 (`docs/criteria.md`: 32–40 = works).
- 9 Dec 2026: audit branch merged into `main` and pushed (up to a2d675b). Web demo fixed (it still loaded the removed
  pose net). `flask` and `scikit-learn` installed in `.venv`.
- Next: user films → `fall_recall.py` → decide fall-vs-lie rule, `fall_speed_stale_s` and detector on real data.
- Later: GPS from FIMI telemetry (unknown if saved), live stream.
