# PR 4b scope note

PR 4a ([issue #1](https://github.com/Xalet-Domotica/home-energy-agent/issues/1), under the PR 4
row of [`plan.md`](plan.md)) added 7-day climate history, two heating detectors
(`overnight_heating`, `high_daytime_setpoint`) and the history-backed night setback. This note
records what it deferred.

## Deferred

Cooling covers two detectors, `overnight_cooling` and `low_cooling_setpoint` (23 °C or lower).
`away_window_runtime` looks at runtime inside a window the user sets. `hybrid_heating_cost`
compares the cost of heating with the gas boiler and with a heat pump or AC. It takes the gas price
from the Energy Dashboard first, with a config value as fallback, and uses a fixed COP that ignores
outdoor temperature.

All new config options, and their eval scenarios, are also part of this work.

## What the deferred items build on

- Climate history holds only the mode, `hvac_action` and the single `temperature` setpoint.
  `current_temperature` is dropped, and so are the `target_temp_low` and `target_temp_high` pair
  that dual-setpoint (`heat_cool`) thermostats use.
- `engine/thermal.py` is heating only. It counts `heating` and `preheating` as runtime and reads
  setpoints in `heat` mode. The privacy filter already lets `cooling` through as an `hvac_action`.
- Runtime comes only from `hvac_action`, never guessed from the mode. A day or night counts only
  when at least 80% of it is known.
- Day is 07:00–23:00 and night is 23:00–07:00, over the last 7 complete local days.
- Setpoints outside 5–35 °C (which covers Fahrenheit devices) are treated as unknown.
- Runtime hours carry no kWh or euro figure. The only gas figure is the meter's 7-day total in m³,
  shown only when the home has exactly one gas meter (in any unit) and it is a cumulative m³
  sensor. It is labelled as total gas, not heating gas.

## Open check

- History includes `hvac_action` and setpoint changes on a live Home Assistant instance.
