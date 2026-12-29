# PR 4a (issue #1): climate history, heating detectors, night setback fix

Branch: `feat/climate-history-pr4a`. One commit per checklist step; test-plan items are ticked when the tests exist.

## Approach
- Read the `climate.*` list on its own, without waiting for the full scan. Apply the same registry and privacy filters.
- Read the last 7 complete local days of history for those entities, time-weighted, with read-only GETs.
- `fetch_climate_history` keeps a row only when state, `hvac_action` or setpoint changes (including to unavailable or missing) and drops `current_temperature`.
- Cap raw rows at 10000 per entity, applied before collapsing (no pagination), and the whole history read at 10 s. Truncated days count as unknown; on timeout, skip thermal findings and keep the rest of Analyze.
- Night is 23:00–07:00, day is 07:00–23:00. Runtime counts only from `hvac_action`, never guessed from the mode.
- A finding needs at least 80% known history on each day it counts. Runtime hours give no kWh or € figure.

## Findings (threshold → evidence → proposal)
- `overnight_heating`: ≥1.5 h on ≥3 nights → nights, hours, setpoints → night setback.
- `high_daytime_setpoint`: ≥21.5 °C while heating mode, ≥2 h by day on ≥3 days → median setpoint, hours → automation: 1 °C lower at 09:00, restore 17:00.
- Night setback fix: built from history, so it appears even if heating is off at Analyze time. Same ID, so it cannot be applied twice.
- If there is one gas meter in the full scan, heating cards also show its 7-day m³, labelled "total gas" (not heating only). No scan or meter, no figure.
- Automations need `hvac_action` history, round setpoints to 0.5 °C (stable hash) and are dropped outside 16–28 °C.

## Checklist and files
- [x] `inventory/`: climate-only list; `privacy.py` keeps history time, state, `hvac_action` and setpoint only.
- [ ] `ha_client.py`, `demo_data.py`: `fetch_climate_history` with transition collapsing, the raw cap and timeout; no write changes.
- [ ] New `engine/thermal.py`: pure runtime math, the two detectors, and a compact per-climate feature summary (entity ID, days covered, day/night heating hours, median setpoints) for future LLM use. Not sent to any prompt in 4a.
- [ ] `engine/proposals.py`, `engine/proposal_text.py`: cards in EN/ES.
- [ ] `agent/deps.py`, `advisor.py`, `harness.py`, `models.py`, `formatters.py`: report and Ask support for the two new codes.
- [ ] `web/app.py`: run the climate read and history before analysis; the full scan stays in parallel.
- [ ] Docs: `DOCS.md`, `CHANGELOG.md`, version.
- Unchanged: `gateway/`, `policy/`, `constraints/`, config options, and the three allowed actions.

## Test plan
- [ ] Fixtures: each threshold just below and at its limit, gaps, unavailable, missing `hvac_action`, DST, °F, heating off at Analyze time.
- [ ] Fixture with ~3600 rows of which only ~50 are transitions: all collapse correctly, nothing is truncated, and runtimes match the uncollapsed rows.
- [ ] Raw cap, and a history timeout that still returns a report.
- [ ] Privacy: injected names and attributes in history never reach findings, the summary or prompts. Client: GET only.
- [ ] Proposals: stable IDs and hashes, bounds, protected entities, approve path with a history-backed automation.
- [ ] Inspect eval: heating-history and injection scenarios; a scorer checking hours against the engine.
- [ ] `ruff check .`, `pytest`, offline eval, `reviewer` subagent before the PR.

## Deferred to `PR4B_PLAN.md`
- Cooling: `overnight_cooling`, `low_cooling_setpoint` (≤23 °C).
- `away_window_runtime`, with a user-set window.
- `hybrid_heating_cost`: gas price from the Energy Dashboard first, config as fallback. COP is a fixed value and ignores outdoor temperature.
- All new config options, and their eval scenarios.

## Open questions (my default)
- Are the thresholds, raw cap and timeout right for your home? (ship as constants)
- Branch from `main` after PR 3 merges? (yes)
- Live HA, 7 days: `climate.t0` has 3582 raw rows (`current_temperature` updates every 2–3 min), `climate.t1` has 49.
- Still to check on live HA: history includes `hvac_action` and setpoint changes for your thermostats.
