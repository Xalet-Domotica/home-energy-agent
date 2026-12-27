# Xalet Energy

This add-on runs the read-only energy advisor inside Home Assistant Ingress. It never calls Home Assistant services and never writes Energy Dashboard preferences.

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

After **Run / Refresh Analysis**, the **Proposals** panel shows read-only previews. The add-on never writes to Home Assistant, so nothing is created or changed until you do it yourself. Each card is one of two kinds:

- **Manual**: something to check or do by hand. These come from the report findings (overnight baseload, EV charging cost, sensor or data gaps), plus one for a window that is open while the heating runs.
- **Automation**: the same kind of preview with the YAML in a closed **Automation YAML** section. To use it, review it and copy it into your Home Assistant automations yourself.

There are two automation templates:

- **Night setback**: lowers a thermostat by 1 °C at 23:00 and restores the scanned setpoint at 07:00. It appears for each climate entity that is in `heat` mode and whose current and lowered setpoints are both within 16–28 °C. Fahrenheit setpoints fall outside that range. The scanned setpoint is whatever was set at analysis time, so check that it is your usual daytime value, especially after a run at night or while a schedule was active.
- **EV off-peak charging**: starts and stops the charger switch around the cheapest hours. It appears only with a time-of-use tariff that has one continuous cheapest window, and exactly one EV charger switch that is available. Every switch that names a known charger in its id, name or registry names and is not an `outlet` counts, including pause, boost, lock or schedule switches, so a second one means no automation. A switch whose name was too long or partly redacted is treated as a possible second charger if its id or any of its names mentions a known charger. Switches named like `Cargador coche` or `Cargador VE` also count, but are never automated on that name alone. Switches whose id or name contains phone, laptop, smart plug or battery charger (also Android, toothbrush, solar charger and inverter charger) are not counted as chargers, even if they name a known one, unless the name was too long or partly redacted. Switches that are hidden, disabled, configuration or diagnostic, or dropped by the privacy filter (for example names with a location word) are not counted either. Chargers with other names or brands are not recognized, so check for a second charger yourself. The single switch is automated only if every other word in its id, name and registry names is a plain charging, car or place word in English or Spanish (or a number), its names hold only letters, numbers, spaces and `-_.:/'` (plus accent marks on letters), and no name is over 120 characters. So an emoji, symbol, bracket or other character in a charger's name blocks the automation. Such a character does not by itself make a switch count as a charger. The demo and auto-discovered homes use flat or sensor tariffs, so it needs a time-of-use YAML in `config_path`.

While the language-model **Recommendations** panel is shown, cards based on report findings are hidden so they are not repeated. Cards based on your devices stay visible. The cards do not show any policy or safety result, and the YAML templates themselves do not check your existing schedules or automations for conflicts.

## Policy and safety checks

Each analysis also runs a policy check and safety checks on every proposal. The results are in the JSON that `/api/analyze` returns. **They are not shown on the cards yet**, so a card can show YAML for a proposal whose JSON result is `blocked`. This version applies nothing, whatever the results say.

The policy check (`policy.outcome`) says what the policy permits:

| Outcome | Meaning |
| --- | --- |
| `read_only` | A manual proposal. |
| `proposal_only` | An automation proposal while `allow_automation_apply` is off. |
| `approval_required` | An automation proposal while `allow_automation_apply` is on. A later version would ask you to approve it. |
| `blocked` | It uses an action other than `climate.set_temperature`, `switch.turn_on` or `switch.turn_off`, it targets a protected entity, or the checks could not be run. |

Protected entities are those whose id looks like a fridge, freezer, router, modem or frost-protection device, in English or Spanish (a fixed list of words, so check your own ids). The match is on the entity id only, so `switch.relay_2` named "Fridge" is not protected.

The safety checks (`constraints`) apply to automation proposals:

- every entity used in a condition or action is in the home inventory and reporting;
- every climate setpoint is within 16–28 °C;
- which existing automations Home Assistant relates to each entity the proposal would act on.

Each result is `pass`, `warn`, `fail` or `unknown`. The `verdict` is `blocked` if any result is `fail`, otherwise `unverified` if any result is `unknown`, otherwise `allowed`. So `allowed` means that no result is `fail` or `unknown`. A manual proposal has no checks, so it is `allowed` with no results. It is separate from the policy outcome, and it is `constraints: null` when the checks could not be run. A related automation is a warning for you to judge, and it may only read the entity, for example as a trigger. An entity that could not be checked is `unknown`.

**`allowed` and `none_found` do not prove that a proposal is safe or free of conflicts.** `allowed` can include warnings. `none_found` misses automations that reach the entity through a device, area, label, group or script, and schedules stored in a thermostat. An entity reported as `not_in_inventory` may still exist in Home Assistant, because the privacy filter and the device classification leave entities out. In demo mode no search is made, and every target reads `none_found`.

## Event log

The add-on records the proposals it has made in `/data/events.db`, a SQLite file in its private storage that survives restarts and updates. Demo mode records nothing. A proposal is recorded once for each version of what it would do, including manual and blocked proposals.

Each row holds a sequence number, the proposal id, a version number, the event type (`proposal_created`), a hash of the proposal's content, the time in UTC, and two chain hashes. Proposal ids contain entity ids, which can include room names. No friendly names or YAML are stored, and the log is not sent to a language model.

The `events` field of the `/api/analyze` JSON reports `ok`, `disabled`, `unavailable` or `chain_broken`, and the number of rows added. The chain is checked once when the add-on starts. If it is broken, nothing more is recorded and the file is left as it is. The chain has no key: it finds accidental edits and missing rows, but not someone who rewrites the whole file or removes the last rows. A problem with the log never stops the report.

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
| `allow_automation_apply` | `false` | Reserved for one-click approval in a later version. When on, automation proposals that pass the policy are marked `approval_required` instead of `proposal_only`. This version applies nothing either way. |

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

The inventory and the proposals are never sent to a language model. The proposals, including entity ids, names and YAML, are shown in your browser. If the entity registry or the states cannot be read, the registry is empty while there are states, or the scan takes more than 10 seconds longer than the analysis, nothing is inventoried and the panel says the home scan was unavailable. The report and the proposals based on findings still work.

## Read-only guarantee

The add-on never writes to Home Assistant. The report reads `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`. Discovery sends the read-only WebSocket commands `energy/get_prefs`, `config/entity_registry/list`, and `config/device_registry/list`, and may `GET /api/states` to confirm candidate sensors and build the home inventory. With `config_path`, the inventory scan sends only `config/entity_registry/list` and reads `GET /api/states`. Outside demo mode, when there are automation proposals, a separate short WebSocket session sends `search/related` for each entity they would act on. Only automation ids are kept from the reply, and automation configurations are never read. Mutating commands are refused. The only thing the add-on writes for proposals is its own event log in `/data`. `SUPERVISOR_TOKEN` and LLM API keys are stripped from logs and error messages.

## Help

Report issues at [https://github.com/Xalet-Domotica/home-energy-agent](https://github.com/Xalet-Domotica/home-energy-agent).
