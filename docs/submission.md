# Text to send with the submission (copy and edit names)

**QyranEye — fall detection in drone video for search and rescue**

QyranEye watches drone video and raises an alarm when a person falls and stays down, so rescuers check that spot
first instead of watching hours of footage. The final decision always stays with a person.

**Try the working prototype:**
- Online demo, with your own video: https://zhangir954--qyraneye-ui.us-east.modal.run. Upload a drone video up to
  30 s, choose the camera view, and get the annotated video and the list of alarms in about 1–5 minutes. It runs on a
  free cloud server that sleeps when nobody uses it: the first visit may take 30–60 s to wake up.
- Project page (in Russian): https://conrad-qyran.pages.dev. Four videos already processed by the system: a real fall
  in the snow → alarm; two people lying down on purpose, filmed by a drone at 10 m, and a person resting in a field,
  filmed from above → no false alarm.

**Status:** working prototype tested on public drone datasets (Okutama-Action, NOMAD, MOD20) with no false alarms on
the clips checked; real falls filmed by our own drone (FIMI X8 SE, 5–20 m) are the next step.

Team: QyranLabs — Yertugan, Zhangir, Nadir
