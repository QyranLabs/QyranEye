# QyranEye — verified facts for the presentation (updated 11 Dec 2026)

Use these numbers and wordings as they are. Everything here is measured (`eval/report.py`, commit 7ea5f0e/1e50f34)
or stated as a plan. Numbers rechecked on 11 Dec 2026 (main, commit 367a414). If a slide needs a number that is not here, ask the team first — do not estimate.

## One-line pitch
QyranEye watches drone video and raises an alarm when a person falls and stays down, so rescuers check that
spot first instead of watching hours of footage. A person always makes the final decision.

## The problem (safe wording)
- After a search flight, rescuers have to watch long drone videos by eye; a small person on the ground is easy to miss.
- A fall followed by lying still is the moment that matters: the person may be injured or unconscious.
- (If you add statistics about accidents or search and rescue in Kazakhstan, cite the source on the slide.)

## The solution — how it works (4 steps)
1. Finds people in every frame (YOLO26 neural network) and tracks each one, correcting for the drone's movement.
2. Reads posture: standing / in between / lying — from the person's shape and, for larger people, body keypoints.
3. Fall or lying down? Speed of the shoulders relative to the feet: fast = fall, slow = lying down on purpose.
4. Confirms: seen lying and not moving for 4 s → **ALARM**. Lay down (fast or slowly) and lies still 8 s → **CHECK** for
   the operator: a person decides whether help is needed.
- Works best with the camera tilted 30–60°. Straight down (90°) it gives only CHECK hints, not alarms: from above a fall
  and lying down look the same.

## Working prototype
- Website: https://conrad-qyran.pages.dev (soon https://qyraneye.space)
- Upload a drone video (up to 30 s) → annotated video + list of alarms in 1–5 minutes, on a free cloud server.
- Three ready examples on the page.

## Measured results (say "development results")
| What | Result |
|---|---|
| People found by the system, 11 test videos (Okutama-Action drone dataset) | 86 % |
| Correct status for people found (standing vs lying) | 87 % |
| False alarms on public drone videos checked (11 + 7 Okutama, 3 NOMAD, 55 MOD20 clips) | **0** |
| Real fall in the snow video | alarm 4 s after the fall (21.0 s) |
| NOMAD drone videos, people lying down on purpose | no false alarm |
| Speed of a fall vs lying down (shoulders, body heights per second) | falls 1.5 and 2.3; lying down 0.83–0.84; squatting 0.92; walking ≤ 0.85 |
| Automated scenario tests | 59 of 61 scenarios pass (the 2 failing are known limits) |
| Detector alone, Okutama test frames it never saw (~2000 people) | standard YOLO26s finds 80 %; after our retraining on drone data 94 % |

## Honest limits (put at least the first two on a slide)
- **The fall alarms we show come from two real videos, neither filmed from a drone:** a stock clip in snow (camera
  near the ground) and a parking-lot clip from the CHAD dataset (fixed camera). No real fall filmed from a drone has
  given an alarm yet; public drone datasets contain no falls. No accuracy claim for real falls yet.
- These are development numbers: the same videos were used to build the system.
- Hard cases: very small people (< 80 px, high altitude), straight-down camera, people hidden in grass, and a person
  lying along the camera's line of sight at 45° (their box looks like a standing person's).
- Lying down quickly on purpose looks like a fall — the operator decides.

## Next steps (plan, not done)
- Own filming with a FIMI X8 SE drone from 14 Dec 2026, 6–20 m, camera tilted 30–60°: 60 staged falls + 96 normal
  actions, 3 people; scored once on the 40 falls of 2 people the system was never tuned on; plus 30–60 min of normal
  activity for false alarms per hour. Success criteria fixed before filming: 32–40 of 40 = "works".
- Detector retrained on drone data (Google Colab, Okutama + SARD, split by video): finds more people (80 → 94 %). An earlier
  retrained version on the same data (93 %) caught no more falls in the full system, so the standard detector stays.
  Retrain again on our own footage.
- Location of the alarm (GPS) from drone telemetry — not yet known whether FIMI X8 SE saves it.
- Pilot with a search-and-rescue team (to be arranged).

## Technology and licences
- Python, YOLO26 (Ultralytics, AGPL-3.0), BoT-SORT tracking, our own fall logic. Our code: AGPL-3.0 (LICENSE).
- Datasets used for testing: Okutama-Action (non-commercial licence), NOMAD (CC BY 4.0), MOD20.
- Commercial use later would need: an Ultralytics licence (or another detector) and our own training data.

## Team
QyranLabs, three people: Yertugan, Zhangir, Nadir. Roles: [Name — role] to be added by the team.
