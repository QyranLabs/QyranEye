# Operator screen (demo)

`index.html` is the operator page made by `tools/operator_page.py` from the system's results
(`results/*_events.csv`, `*_checks.csv`). Open it in a browser; the "watch video" links play the
annotated clips next to it.

- **ALARM (FALL)**: `mixkit_man_falls_snow_23814` — a real fall in snow, alarm at 21.0 s.
- **CHECK**: `yoga_7425271` — filmed from straight above, the system cannot tell "lay down fast" from
  "fell", so it asks the operator to look (CHECK reason `nadir`) instead of raising an alarm.

Videos are the system's annotated outputs, re-encoded to 720p. Sources: Mixkit and Pexels (free licenses).
Regenerate: `.venv/bin/python tools/operator_page.py`, then copy `results/operator.html` here.
