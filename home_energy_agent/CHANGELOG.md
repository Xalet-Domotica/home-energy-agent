# Changelog

## 0.7.0

- Add two heating findings from the last 7 complete days of climate history: `overnight_heating` (at least 1.5 h on 3 nights) and `high_daytime_setpoint` (at least 21.5 °C for 2 h on 3 days). They have no kWh or euro figure.
- Add a daytime setpoint reduction automation (09:00 to 17:00).
- Automations built from history take their restore temperature from 17:00–23:00, round down to 0.5 °C, and are offered only if no step is above the lowest setpoint of the past week for its time. When there is climate history, the scan-based night setback uses the same evening median and veto, so the time of the run does not change its values. This proves only the past week.
- A manual heating card says that a setback applied earlier keeps running. These cards stay visible beside the model's recommendations.
- With an `overnight_heating` finding, the night setback (23:00 to 07:00) is now built from history, so it also appears when the heating is off at analysis time.
- Heating cards show total gas use in m³ (not only heating) when there is one gas meter. It is left out if the meter reading goes down.
- A failed or timed-out climate read shows a warning in the panel, and that analysis offers no night setback. Neither does a climate whose history was not read, or was cut off by the row limit.
- Heating detection needs `hvac_action`. Fahrenheit and `heat_cool` setpoints are not used.
- **Privacy:** when there is a heating finding and a model is configured, its numbers are sent to the model. The climate entity id is not: the model sees `thermostat Z1`, `thermostat Z2` and so on, also in place of ids typed in an Ask question.
- To fit small local models, Ask may leave out the hourly electricity rows for a question that is only about heating. It then has daily totals and cannot give hourly values. Days with missing hours, or only partly inside the window, are marked partial.
- Heating hours, night and day counts and setpoints written by a model are checked against the engine. A wrong one that is recognized gets one retry with the exact figures, then the engine's sentence replaces what was said about heating. The check matches words, so it can miss an unusual phrasing. The summary always includes the engine's heating sentence.
- Analyze can take longer. The `energy-advisor analyze` command does not include heating findings.

## 0.6.0

- **Upgrade warning:** if you already set `allow_automation_apply: true`, you get a live **Approve** button after upgrading. It creates automations in Home Assistant. Turn the option off first if you do not want that. Anyone who can open the panel may approve.
- Add **Approve**, **Reject**, **Disable** and **Remove** for automation proposals, a **Managed by Xalet Energy** list and an **Audit history**. Cards now show the policy and safety reasons.
- The add-on can now write to Home Assistant: it creates and deletes automation configs with `xalet_energy_` ids, and turns those automations off. Nothing is written without a button press.
- Disable and remove do not restore a lowered setpoint or stop a running charger.
- Add the `protected_entities` option (`--protected-entity`): extra entity id globs that no proposal may target. It does not affect applied automations.
- The `/api/proposals` routes answer only the Ingress proxy and loopback. Standalone users add addresses with `--write-client`. Other routes are not restricted this way.
- The event log records approvals, rejections, failures, disables and removals. An existing log is used as it is.
- These write paths are tested only against a simulated Home Assistant, not a live instance.

## 0.5.0

- Check every proposal against a policy and against safety checks: allowed actions, protected entities (matched on entity ids, not names), entity availability, 16–28 °C setpoint bounds and related automations. The results are in the `/api/analyze` JSON and are not shown on the cards yet. This version applies nothing to Home Assistant.
- The safety verdict is `blocked` when a check fails, `unverified` when a check could not be made, and `allowed` otherwise.
- `allowed` and `none_found` do not prove that a proposal is safe or free of conflicts. The search misses automations that reach an entity through a device, area, label, group or script, and schedules stored in a thermostat.
- New read from Home Assistant: outside demo mode, when there are automation proposals, the WebSocket command `search/related` is sent for each entity they would act on. Automation configurations are never read.
- Record proposals in a local event log, `/data/events.db`. Rows hold ids, hashes and times. The ids include entity ids, which can include room names, but no friendly names. Demo mode records nothing.
- Add the `allow_automation_apply` option, off by default. When on, automation proposals that pass the policy are marked `approval_required`; this version still applies nothing.
- Add the `--allow-automation-apply` and `--events-db PATH` flags to `energy-advisor serve`.
- Fix the English option translations (`translations/en.yaml`), which did not parse as YAML.

## 0.4.0

- Add a **Proposals** panel with read-only previews: manual steps from the report findings and an open-window check, and two automation templates (night setback and EV off-peak charging) with YAML to copy by hand. Nothing is written to Home Assistant.
- Scan the home for energy-related devices through a privacy filter. In `config_path` mode this adds reads of the entity registry and `GET /api/states`. `/api/analyze` now returns the scan status (`scanned` or `unavailable`), counts, and the proposals with entity ids, names and YAML to your browser.
- Never send the home inventory or the proposals to the language model.
- Behaviour change: entity ids from private domains such as `person`, `device_tracker`, `zone`, `camera` or `calendar` are now rejected in the YAML config, the entity override options and the Energy Dashboard mapping. Point those settings at a sensor instead.

## 0.3.12

- Reorganize the discovery and answer-checking code into separate internal packages. Nothing changes in how the add-on behaves.

## 0.3.11

- Collapse Deterministic findings into a closed details section at the bottom of the Ingress report, with the finding count in the heading.
- Hide Sensor health and data gaps when import hours, price hours, unavailable sensors, and data gaps are all clear, and list only the active anomalies when the panel is shown.
- Render the report summary as readable paragraphs, lists, and a solid-border overnight EV charging note, including simple `**bold**` spans, without using raw HTML.

## 0.3.10

- Keep `overnight_ev_charging` in engine findings and the Ask snapshot so overnight EV charging is not treated as an unexplained baseload spike.
- Leave informational overnight EV charging out of Recommendations, and put the factual charging-cost explanation in the report summary once instead of an `n/a` card that repeated the same sentence.

## 0.3.9

- Give Ask the full hourly electricity CSV for the analysis window, including daytime solar, instead of daily totals plus overnight hours only.
- Keep deterministic period metrics, findings, and daily totals at the top of the snapshot so small models do not have to sum 168 rows.
- Add a factual Sensor coverage block that lists configured hourly series and names signals that are not tracked, such as EV, battery SoC, per-appliance meters, gas, or a flat-rate tariff schedule.
- Tell the model to use the CSV rows and pre-computed totals, and to call a series missing only when coverage or a CSV cell says so.
- Define `"-"` as a missing CSV reading, keep the full-window CSV when a question names more than one date, and cap hourly CSV rows to the most recent 7 days on longer windows.

## 0.3.8

- Restyle Ask as a chat thread above the question box, with Send / Enter, starter questions, and Clear chat / Limpiar chat.
- Keep Ask progress, errors, and answers in that thread instead of flashing "Asking…" at the top of the Ingress panel.
- Stream honest harness stages from `POST /api/ask/stream` while the model runs, then collapse those steps above the guarded answer.
- Keep `POST /api/ask` unchanged, including euro rounding and the cost-versus-savings polarity check.

## 0.3.7

- Keep Ask answers that give forward-looking savings advice, such as "How would I save money and why?", instead of treating ordinary "save" or "potential savings" wording as a cost-polarity inversion.
- Still reject replies that claim the home already saved money or that net cost or overnight extra cost was savings.
- When a polarity fallback is required, include the report findings and recommended actions with the net cost.

## 0.3.6

- Rename the add-on, repository, Ingress panel, and web UI display name to **Xalet Energy**. The add-on slug stays `home_energy_agent`, the image stays `ghcr.io/xalet-domotica/home-energy-agent`, and existing installs upgrade in place.
- Keep the Python package `energy_advisor` and the `energy-advisor` CLI unchanged.
- Record a Discovery note in demo mode so the Ingress panel can show that Energy Dashboard discovery did not run.

## 0.3.5

- Raise the Home Assistant discovery WebSocket frame limit to 32 MiB so `config/entity_registry/list` can succeed on instances with hundreds of entities.
- Keep Energy Dashboard discovery working when the entity registry, device registry, or `/api/states` fails, and record a short secret-redacted Discovery note plus a warning log so errors such as unauthorized, PayloadTooBig, or timeout are visible.
- Skip the device registry command when the WebSocket closes after a failed entity registry read, so Discovery notes do not repeat the same connection error.

## 0.3.4

- Auto-detect Huawei FusionSolarPlus EV chargers whose device model or name is `Charger`, including Energy Dashboard kWh meters that 0.3.3 missed because the entity ID had no `scharger`, `ev`, or `wallbox` token.
- Prefer the cumulative lifetime `total_energy` meter over a sibling session `energy_charged` counter on the same charger device.
- Keep ignoring phone, laptop, battery, solar, and inverter chargers, and generic smart-plug meters.

## 0.3.3

- Auto-detect a battery charge-percent sensor from the same Home Assistant device as the Energy Dashboard battery kWh meters, preferring the primary `state_of_charge` reading over module or pack duplicates.
- Auto-detect a single high-confidence EV charger cumulative kWh meter from device metadata and entity names, preferring lifetime totals over session counters.
- Leave `ev_charger` unset when more than one plausible charger is found, and list those entity IDs in Discovery notes so `ev_charger_entity` can be set in Add-on Options.
- Keep Energy Dashboard discovery working when the entity registry, device registry, or `/api/states` is unavailable. Explicit `battery_soc_entity` and `ev_charger_entity` overrides still win, and Discovery notes then name the override sensors.
- Skip EV charger auto-detection when the entity registry is unavailable, treat a charger as on the Energy Dashboard if any of its meters is listed, and take battery percent from the first battery source when several batteries are present.

## 0.3.2

- Give Analyze and Ask the hourly import, export, solar, and EV series so a question about one night can cite those kilowatt-hours.
- Subtract EV charging from overnight import before flagging `high_overnight_baseload`, and attribute an explained night to `overnight_ev_charging`.
- Add optional `ev_charger_entity` and `battery_soc_entity` Add-on Options that layer on Energy Dashboard auto-discovery.
- Tell the language model that net cost and overnight extra cost are money paid, never savings, and round euro figures in model payloads to two decimals.
- Replace the generic fallback recommendation with finding-specific actions and stop repeating the finding date in the evidence line.

## 0.3.1

- Wrap long Home Assistant entity IDs in the Ingress UI so mobile screens do not scroll sideways.
- Keep real warnings at the top, and move informational discovery notes into a collapsed section below the headline metrics.
- Compute self-consumption from hours where both solar and export samples exist, so a missing hour on one sensor no longer hides the ratio or mixes unmatched totals.
- Clamp self-consumption to 0–100% so export above solar, such as a battery discharging to the grid, does not show a negative percentage.

## 0.3.0

- Let the Ingress UI configure and test Deterministic, Ollama, OpenAI, or Anthropic without a blind restart.
- Detect installed Ollama models from the UI and keep API keys out of every response.
- Apply a model choice to the current session; persist it in Add-on Options for later restarts.

## 0.2.0

- Package the read-only energy advisor as a Home Assistant add-on with Ingress on port 8099.
- Auto-discover Energy Dashboard meters through the Supervisor Core proxy.
- Start in deterministic mode so the add-on boots before an LLM is configured.
- Publish one multi-arch GHCR image instead of building from a duplicated source tree.
