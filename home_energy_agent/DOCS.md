# Xalet Energy

This add-on runs the Xalet Energy advisor inside Home Assistant Ingress. The report only reads. The add-on changes automations only when you press **Approve**, **Disable** or **Remove** (see [What the add-on writes](#what-the-add-on-writes)), and it never writes Energy Dashboard preferences.

The engine computes kilowatt-hours and euros. An optional language model only explains that summary.

## Install

1. Add this repository in **Settings → Apps → Install app → ⋮ → Repositories**.
2. Install **Xalet Energy**.
3. Start the add-on and open the **Xalet Energy** panel.

Supervisor injects `SUPERVISOR_TOKEN`. The add-on talks to Core through `http://supervisor/core` and does not need a long-lived access token.

Supervisor pulls `ghcr.io/xalet-domotica/home-energy-agent` for the `version` in `config.yaml`. Docker selects `linux/amd64` or `linux/arm64` from that multi-arch manifest. When this repository is made public, set the GHCR package to Public so installs can pull the image.

## Model setup in the Ingress UI

The panel starts in deterministic mode. Use **Language model** to configure and test a provider without a blind restart:

1. Choose **Deterministic (No LLM)**, **Ollama (Local)**, **OpenAI**, or **Anthropic**.
2. For Ollama, enter the base URL and click **Test connection & detect models**. The UI lists models from `GET /api/tags`. Both `http://host:11434` and `http://host:11434/v1` work. If the host is unreachable, set `OLLAMA_HOST=0.0.0.0` on the Ollama machine and allow port `11434`.
3. For OpenAI or Anthropic, pick a model and paste an API key only when the UI does not already report that a key is configured.
4. Click **Apply for this session**, then **Run / Refresh Analysis**.

Apply updates the current session immediately. The next **Run / Refresh Analysis** uses that provider. Follow-up questions use the applied mode once an analysis snapshot exists: applying Deterministic disables Ask, and applying a model enables Ask against the cached snapshot. Ask opens a chat thread above the question box. **Send** or **Enter** posts the question, **Shift+Enter** inserts a newline, and the panel streams live stages such as loading the snapshot, thinking with the selected model, and checking numbers. To keep the same provider after an add-on restart, save the matching values in **Configuration**:

| UI choice | Add-on Options |
| --- | --- |
| Deterministic (No LLM) | `no_llm: true` |
| Ollama | `no_llm: false`, `model: ollama:<name>`, `ollama_base_url` |
| OpenAI | `no_llm: false`, `model: openai:<name>`, `openai_api_key` |
| Anthropic | `no_llm: false`, `model: anthropic:<name>`, `anthropic_api_key` |

API keys stay masked. They are never written to the add-on log or returned by the UI.

## Proposals

After **Run / Refresh Analysis**, the **Proposals** panel shows previews. An analysis creates and changes nothing in Home Assistant. Each card is one of two kinds:

- **Manual**: something to check or do by hand. These come from the report findings (overnight baseload, EV charging cost, sensor or data gaps, and a [heating finding](#heating-findings) with no automation), plus one for a window that is open while the heating runs.
- **Automation**: the same kind of preview with the YAML in a closed **Automation YAML** section. To use it, review it, then either approve it on the card or copy the YAML into your Home Assistant automations yourself. Do not do both, or you get two copies.

There are three automation templates:

- **Night setback**: lowers a thermostat at 23:00 and restores it at 07:00, only while it is in `heat` mode. There is at most one per climate entity, built in one of two ways:
  - With an `overnight_heating` [finding](#heating-findings), it comes from history, so it can appear even when the heating is off at analysis time. 07:00 restores the median heating setpoint from 17:00 to 23:00. 23:00 sets 1 °C below that, or the median night setpoint if that is lower.
  - Without that finding, the entity must be in `heat` mode at analysis time. With climate history, 07:00 restores the median heating setpoint from 17:00 to 23:00 and 23:00 sets 1 °C below it, so the time of the run does not change the values. It is left out if there is no evening heating setpoint, or if either step is above the lowest setpoint of the past week for its time (see below). If the history was read and holds nothing for the entity, it comes from the scan: 23:00 lowers the current setpoint by 1 °C and 07:00 restores it. That setpoint is whatever was set at analysis time, so check that it is your usual daytime value, especially after a run at night or while a schedule was active. If the history could not be read, or was not read for this entity, there is no night setback: nothing shows that it would not raise your home.

  Both setpoints must be within 16–28 °C. Fahrenheit setpoints fall outside that range. All versions use the same proposal id.
- **Daytime setpoint reduction**: for a `high_daytime_setpoint` finding, takes the median heating setpoint from 17:00 to 23:00, which must be at least 21.5 °C, sets 1 °C below it at 09:00 and sets it again at 17:00, only in `heat` mode.
- **EV off-peak charging**: starts and stops the charger switch around the cheapest hours. It appears only with a time-of-use tariff that has one continuous cheapest window, and exactly one EV charger switch that is available. Every switch that names a known charger in its id, name or registry names and is not an `outlet` counts, including pause, boost, lock or schedule switches, so a second one means no automation. A switch whose name was too long or partly redacted is treated as a possible second charger if its id or any of its names mentions a known charger. Switches named like `Cargador coche` or `Cargador VE` also count, but are never automated on that name alone. Switches whose id or name contains phone, laptop, smart plug or battery charger (also Android, toothbrush, solar charger and inverter charger) are not counted as chargers, even if they name a known one, unless the name was too long or partly redacted. Switches that are hidden, disabled, configuration or diagnostic, or dropped by the privacy filter (for example names with a location word) are not counted either. Chargers with other names or brands are not recognized, so check for a second charger yourself. The single switch is automated only if every other word in its id, name and registry names is a plain charging, car or place word in English or Spanish (or a number), its names hold only letters, numbers, spaces and `-_.:/'` (plus accent marks on letters), and no name is over 120 characters. So an emoji, symbol, bracket or other character in a charger's name blocks the automation. Such a character does not by itself make a switch count as a charger. The demo and auto-discovered homes use flat or sensor tariffs, so it needs a time-of-use YAML in `config_path`.

A card built from history is offered only if **no step is above the lowest `heat` setpoint of the past 7 days for the time it holds**: the 09:00 step against 09:00–17:00, the 17:00 step against 17:00–23:00, the 23:00 step against 23:00–07:00, and the 07:00 step against the setpoint in effect at 07:00 (it holds until your schedule next changes). The first and last 5 minutes of each period are ignored. A period that is less than 80% known on any day, or that never had a `heat` setpoint, does not count as safe. A history cut off by the row limit ([Heating findings](#heating-findings)) does not count as safe either. A card that comes from a heating finding is then a manual card; the night setback of a thermostat without an `overnight_heating` finding is left out. So a home whose evening setpoint is higher than its 07:00 one gets no night setback.

**This proves only the past week.** A different week (holidays, another season, a changed schedule) can have a lower setpoint at those times, and then **an automation can raise the temperature**.

The values come from 17:00–23:00, which neither history card lowers, so running the analysis again after applying one or both gives the same cards while the thermostat still qualifies. A setback that reduces night heating enough can end the `overnight_heating` finding.

While the language-model **Recommendations** panel is shown, cards based on report findings are hidden so they are not repeated. Manual heating cards and cards based on your devices stay visible. Cards show the reasons from the policy and safety checks. The YAML templates themselves do not check your existing schedules or automations for conflicts.

## Heating findings

In the panel, **Run / Refresh Analysis** also reads the history of your `climate` entities for the last 7 complete local days (midnight to midnight, today excluded). Day is 07:00–23:00. Night is 23:00–07:00, so those days hold 6 nights.

| Finding | Threshold | Automation |
| --- | --- | --- |
| `overnight_heating` | At least 1.5 h of heating in a night, on at least 3 nights. | Night setback. |
| `high_daytime_setpoint` | A setpoint of at least 21.5 °C in `heat` mode for at least 2 h of the day (added up), on at least 3 days. | Daytime setpoint reduction. |

- A day or night counts only when at least 80% of its history is known.
- **Heating time comes only from `hvac_action`** (`heating` or `preheating`), never from the mode. A thermostat that does not report it gets no `overnight_heating` finding. It can still get `high_daytime_setpoint`, but only as a manual card.
- Setpoints are read only in `heat` mode. **A thermostat in `heat_cool` mode** gets no `high_daytime_setpoint` finding from that time, and no night setback from those setpoints.
- **Fahrenheit is not converted.** Setpoints outside 5–35 are ignored, so a Fahrenheit thermostat gets no `high_daytime_setpoint` finding. It can get `overnight_heating` as a manual card.
- A finding gets a manual card instead of an automation when the entity is unavailable or not in the home scan, uses Fahrenheit, its history has no usable setpoints between 16 and 28 °C, or a step would be above the past week's setpoints ([Proposals](#proposals)). Setpoints in automations built from history are rounded down to 0.5 °C.
- A manual card can replace an automation you applied or rejected earlier. **An applied setback keeps running**; disable or remove it from the **Managed by Xalet Energy** list. The same applies when the snapshot night setback stops being offered.
- **Findings give hours, counts and setpoints, with no kWh or euro figure.**
- **Figures a model writes are checked against these.** With a finding, the summary always ends up with one sentence built by the engine. If the summary or an Ask answer gives other heating hours, counts or setpoints, the model is asked once more with the exact figures, which takes longer. If it is still wrong, the engine's sentence replaces what it wrote about heating. The check matches words, so it can miss an unusual phrasing, and it can also replace a correct sentence that mixes heating with something else. The finding cards always show the engine's own figures.
- When the home scan found exactly one gas meter that is a cumulative sensor in m³, the heating cards also show its use over the same 7 days. It is **total gas**, not only heating. It is left out if the history does not cover the whole window, or if the meter reading goes down at any point (a reset or a bad reading).
- Only the newest 10,000 history rows of each climate entity are used; older time counts as unknown. The history read is limited to 10 seconds. If it, or listing the climate entities, fails or takes longer than its limit, there are no heating findings and no night setback, the panel shows a warning and the rest of the report is unaffected. With `auto_discover`, a failed home scan is shown as an unavailable home scan instead.
- **Analyze can take longer**, because this read runs before the analysis. Listing the climate entities and reading the gas meter are limited to 10 seconds each.
- **The `energy-advisor analyze` command does not include heating findings.** They appear only in the web panel.

## Policy and safety checks

Each analysis also runs a policy check and safety checks on every proposal. The results are in the JSON that `/api/analyze` returns, and the cards show their reasons. **A card can still show YAML, with Copy YAML, for a proposal that is `blocked`**: it has no Approve button, but nothing stops you pasting it.

The policy check (`policy.outcome`) says what the policy permits:

| Outcome | Meaning |
| --- | --- |
| `read_only` | A manual proposal. |
| `proposal_only` | An automation proposal while `allow_automation_apply` is off. |
| `approval_required` | An automation proposal while `allow_automation_apply` is on. You may approve it if the safety verdict is also `allowed`. |
| `blocked` | It uses an action other than `climate.set_temperature`, `switch.turn_on` or `switch.turn_off`, it targets a protected entity, or the checks could not be run. |

Protected entities are those whose id looks like a fridge, freezer, router, modem or frost-protection device, in English or Spanish (a fixed list of words, so check your own ids). The match is on the entity id only, so `switch.relay_2` named "Fridge" is not protected. Add your own globs with the `protected_entities` option (see [Options](#options)); they add to this list and cannot remove from it.

The safety checks (`constraints`) apply to automation proposals:

- every entity used in a condition or action is in the home inventory and reporting;
- every climate setpoint is within 16–28 °C;
- which existing automations Home Assistant relates to each entity the proposal would act on.

Each result is `pass`, `warn`, `fail` or `unknown`. The `verdict` is `blocked` if any result is `fail`, otherwise `unverified` if any result is `unknown`, otherwise `allowed`. So `allowed` means that no result is `fail` or `unknown`. A manual proposal has no checks, so it is `allowed` with no results. It is separate from the policy outcome, and it is `constraints: null` when the checks could not be run. A related automation is a warning for you to judge, and it may only read the entity, for example as a trigger. An entity that could not be checked is `unknown`.

**`allowed` and `none_found` do not prove that a proposal is safe or free of conflicts.** `allowed` can include warnings. `none_found` misses automations that reach the entity through a device, area, label, group or script, and schedules stored in a thermostat. An entity reported as `not_in_inventory` may still exist in Home Assistant, because the privacy filter and the device classification leave entities out. In demo mode no search is made, and every target reads `none_found`.

## Approve, reject, disable and remove

Each automation card has its own buttons. **Approve** is offered only when `allow_automation_apply` is on, the policy outcome is `approval_required` and the safety verdict is `allowed` (`unverified` blocks). Reject, Disable and Remove work with the option off.

**Anyone who can open the panel may approve.** The add-on does not check which Home Assistant user clicked, and the event log does not record it.

| Button | What it does |
| --- | --- |
| Approve | After a confirmation, creates the automations shown on the card. |
| Reject | Records that you do not want this version of the proposal. Home Assistant is not touched. You can still approve it later. |
| Disable | Turns the applied automations off. Turn them on again in Home Assistant if you want. |
| Remove | Deletes the automations. Ones that are already gone count as removed. |

Before it writes anything, Approve reads the home again and repeats the policy and safety checks. It also checks that the automations on the card are the ones it would send, that their ids are free, and that Home Assistant answers a delete request. If an automation with one of those ids already exists, nothing is written and the card offers Remove. The card carries a SHA-256 digest of the ids and full configs, wording included. The digest has no key: it detects a difference between what was shown and what would be sent, and proves nothing about who approved. Changing the language changes the wording, so run the analysis again.

Approve and Reject act on the latest analysis, which is kept in memory. After a restart or a new analysis, you may be asked to run it again. Disable and Remove need only the event log, and are also in the **Managed by Xalet Energy** list, which needs no analysis.

### States

| State | Meaning | Buttons |
| --- | --- | --- |
| `pending` | Nothing decided. | Approve, Reject |
| `rejected` | Rejected, and the proposal has not changed since. | Approve |
| `applying` | An approval is running now. | none |
| `interrupted` | An approval was claimed but no outcome was logged, for example after a restart. It is never resumed or cleaned up on its own. | Remove |
| `applied` | The automations were created. | Disable, Remove |
| `disabled` | Turned off by Disable. | Remove |
| `failed` | Applying failed and the cleanup was confirmed. | Approve, Reject |
| `cleanup_needed` | Applying failed and something may still be in Home Assistant. | Remove |
| `removed` | Removed. | Approve, Reject |

The state comes from the event log, not from Home Assistant. If you turn off, edit or delete an automation in Home Assistant, the panel does not notice.

### When applying fails

The automations are written one at a time, the second one first (the restore or stop half), and each must appear in Home Assistant before the next is written. If something fails, the add-on tries to delete what it wrote and offers the YAML to copy. This cleanup is best effort: if it cannot be confirmed, the state is `cleanup_needed` and you should check Home Assistant.

- If the first automation written loads turned off, Approve rolls back. If only the last one written loads off, it is kept and the panel says that one automation is off.
- A setup whose `automations.yaml` is not the one Home Assistant's editor writes to is expected to fail this way, because the new automation never appears.

### Rollback limits

- Disable and Remove do not restore devices. A lowered thermostat setpoint stays lowered, and a running charger stays on.
- Remove deletes the automations even if you have edited them in Home Assistant.
- Home Assistant rewrites the whole `automations.yaml` when an automation is saved. From its source code, it may drop comments and add ids to entries without one.
- A new `protected_entities` glob blocks new approvals. It does not disable or remove automations that are already applied.
- If the event log **cannot be opened when the add-on starts**, there is no Disable or Remove. Delete the automations in Home Assistant. Their ids start with `xalet_energy_`.
- If the log becomes unreadable later, the managed list is empty. Delete the automations in Home Assistant.

These write paths have been tested only against a simulated Home Assistant, not a live instance.

## What the add-on writes

In Home Assistant, only automations whose config id is `xalet_energy_<16 hex>_<number>`:

| Request | When |
| --- | --- |
| `POST /api/config/automation/config/{id}` | Approve. |
| `DELETE /api/config/automation/config/{id}` | Remove, the cleanup after a failed Approve, and once before Approve on an unused id, to check that deleting works. |
| `POST /api/services/automation/turn_off` | Disable, for the matching `automation.*` entity only. |

To check these, it reads `GET /api/config/automation/config/{id}` for its own ids and `GET /api/states`. Outside Home Assistant, it writes its event log.

## Who can reach the add-on

The `/api/proposals` routes, which approve, reject, disable, remove and list the history, answer only the Ingress proxy (`172.30.32.2`) and the add-on itself over loopback. **The other routes are not restricted this way.** `/api/analyze`, `/api/ask`, `/api/ask/stream` and `/api/llm*` answer any client that can reach the port, including other containers on the add-on network.

## Event log

The add-on records proposals and decisions in `/data/events.db`, a SQLite file in its private storage that survives restarts and updates. Demo mode records nothing. A proposal is recorded once for each version of what it would do, including manual and blocked proposals.

Each row holds a sequence number, the proposal id, a version number, the event type, a hash, the time in UTC, and two chain hashes. The hash is of the proposal's content for `proposal_created` and `proposal_rejected`, and the approval digest for the other types. It is empty when an automation without a logged approval is removed. Proposal ids contain entity ids, which can include room names. No friendly names or YAML are stored, and the log is not sent to a language model.

| Event type | Meaning |
| --- | --- |
| `proposal_created` | The analysis made this proposal. |
| `proposal_approved` | An approval started. |
| `proposal_rejected` | Rejected. |
| `automation_applied` | The automations were created. |
| `automation_apply_failed` | Applying failed and nothing is left in Home Assistant. |
| `automation_rollback_failed` | Applying failed and something may remain. |
| `automation_disabled` | Disabled. |
| `automation_removed` | Removed. |

The **Audit history** section shows the newest 100 events. The `events` field of the `/api/analyze` JSON reports `ok`, `disabled`, `unavailable` or `chain_broken`, and the number of rows added. The hash chain is checked when the add-on starts, before each Approve and Reject, and when the history is loaded. **A broken chain blocks Approve and Reject only.** Disable and Remove still work from the managed list and are still logged. If the chain is broken at startup, new proposals are not recorded. The chain has no key: it finds accidental edits and missing rows, but not someone who rewrites the whole file or removes the last rows. A problem with the log never stops the report.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `auto_discover` | `true` | Map meters from the Energy Dashboard, then look up battery percent and EV charger sensors from the read-only entity registry, device registry, and current states. |
| `demo` | `false` | Use the built-in 7-day demo home. No Home Assistant reads. |
| `config_path` | unset | Optional YAML under the read-only Home Assistant config mount, for example `/config/energy-advisor.yaml`. When set, auto-discovery is skipped. |
| `ev_charger_entity` | unset | Optional cumulative kWh EV charger sensor. Layers on top of `auto_discover`. Use a `total_increasing` energy meter, not a power (W) sensor. |
| `battery_soc_entity` | unset | Optional battery state-of-charge sensor in percent (0–100). Layers on top of `auto_discover`. Do not use a charge or discharge kWh meter. |
| `no_llm` | `true` | Start in deterministic mode so the add-on boots before an LLM is configured. The Ingress UI can still test and apply a model later. |
| `model` | unset | `ollama:<model>`, `openai:<model>`, or `anthropic:<model>`. |
| `ollama_base_url` | unset | Ollama URL. Use the host LAN address, for example `http://192.168.1.10:11434/v1`, or `http://<ollama-addon-hostname>:11434/v1` when Ollama runs as another add-on. A URL without `/v1` is accepted. |
| `openai_api_key` | unset | OpenAI key. Stored as a password option and never written to the log. |
| `anthropic_api_key` | unset | Anthropic key. Stored as a password option and never written to the log. |
| `timeout` | unset | LLM HTTP timeout in seconds. |
| `language` | `en` | `en` or `es`. |
| `timezone` | unset | IANA timezone for live hour buckets, for example `Europe/Madrid`. |
| `allow_automation_apply` | `false` | Offer **Approve** on automation proposals that pass the policy and the safety checks. See [Approve, reject, disable and remove](#approve-reject-disable-and-remove). |
| `protected_entities` | `[]` | Extra entity id globs that no proposal may target, such as `switch.*pump*`. They are added to the built-in list and cannot remove from it. Use lowercase with exactly one dot; `[...]` is not supported, and an invalid glob stops the add-on from starting. Applied automations are not affected. |

Restart the add-on after saving options if you want those values to become the new startup defaults.

## Data sources

Leave `auto_discover` on when the Energy Dashboard already has a grid import meter and a price. Turn `demo` on to try the UI without live sensors. Set `config_path` only when you keep a custom advisor YAML in the Home Assistant configuration folder. That folder is mounted read-only at `/config`.

The Energy Dashboard does not label an EV charger, and a battery source may list only kWh charge or discharge meters. Auto-discovery looks up a primary battery percent sensor on the same device and a single high-confidence EV charger energy meter. If more than one charger is plausible, set `ev_charger_entity`. Set `battery_soc_entity` when you want a specific percent sensor. Those options always override auto-detected values.

Entity ids from private domains, such as `person`, `device_tracker`, `zone`, `camera` or `calendar`, are rejected in the YAML, in `ev_charger_entity` and `battery_soc_entity`, and in the Energy Dashboard mapping. The check looks at the domain only: a configured `sensor` is accepted whatever it reports, and its id can reach the language model.

### Home inventory

To prepare device-based proposals, each analysis also scans the home:

- With `auto_discover`, the scan reuses the entity registry and the `GET /api/states` response that discovery reads.
- With `config_path`, it reads `config/entity_registry/list` over the WebSocket and `GET /api/states`.
- With `demo`, it uses built-in sample devices and reads nothing from Home Assistant.

A privacy filter runs first. It keeps only `sensor`, `binary_sensor`, `climate`, `switch`, `water_heater`, `number` and `automation` entities and a few of their attributes, so people, trackers, zones, cameras and calendars are dropped. It also drops occupancy, presence and motion sensors, location, address and Wi-Fi name sensors, phone and location integrations, and hidden, disabled, diagnostic and configuration entities, and it redacts text in names that looks like a secret, email address, URL, network address, coordinates, phone number or password. Entity ids are not redacted or dropped for long numbers, because real meter ids contain serial numbers.

The filter cannot recognise everything. A person's name inside an entity id or a friendly name, or an unusually named personal sensor, can get through.

The inventory and the proposals are never sent to a language model. [Heating findings](#heating-findings) are part of the report, so **when there is one and a model is configured, its counts, hours and setpoints are sent to the model**, in the analysis and in Ask. The climate entity id is not sent, because it can include names and rooms: the model gets `thermostat Z1`, `thermostat Z2` and so on, numbered in entity id order, and the id is put back in its answer where it uses such a label. In a question you type in Ask, climate entity ids are replaced the same way before it is sent (an id with no heating finding becomes `a thermostat`). The rest of the question, including any room or person name you type, is sent as written. Of each climate history row, only the time, mode, `hvac_action` and setpoint are kept. The gas figure is not sent. The proposals, including entity ids, names and YAML, are shown in your browser. If the entity registry or the states cannot be read, the registry is empty while there are states, or the scan takes more than 10 seconds longer than the analysis, nothing is inventoried and the panel says the home scan was unavailable. The report and the proposals based on findings still work.

## Reads

The report reads `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`. For [heating findings](#heating-findings), the panel also reads climate history and, when there is a finding and one gas meter, that meter's history, both with `GET /api/history/period/{start}`. With `config_path`, listing the climate entities sends `config/entity_registry/list` and `GET /api/states` once more. Discovery sends the read-only WebSocket commands `energy/get_prefs`, `config/entity_registry/list`, and `config/device_registry/list`, and may `GET /api/states` to confirm candidate sensors and build the home inventory. With `config_path`, the inventory scan sends only `config/entity_registry/list` and reads `GET /api/states`. Outside demo mode, when there are automation proposals, a separate short WebSocket session sends `search/related` for each entity they would act on, during analysis and again on Approve. Only automation ids are kept from the reply. An analysis never reads automation configurations; the action buttons read only those with Xalet Energy's own ids. `SUPERVISOR_TOKEN` and LLM API keys are stripped from logs and error messages.

## Help

Report issues at [https://github.com/Xalet-Domotica/home-energy-agent](https://github.com/Xalet-Domotica/home-energy-agent).
