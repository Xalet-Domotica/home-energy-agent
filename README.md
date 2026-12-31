# Xalet Energy

**Do yourself a favor: stop staring at graphs and start saving.** Xalet Energy reads your last 7 days of Home Assistant data, finds where your money leaks (night baseload, EV charging at peak, heating left on overnight) and proposes fixes for you to approve. Night baseload and some EV findings show their estimated € impact over those 7 days.

The numbers always come from the engine. A language model never calculates them. The report only reads from Home Assistant. Automations are created, disabled or removed only when you press the button for it; see [What the add-on writes](home_energy_agent/DOCS.md#what-the-add-on-writes).

This project is released under the [MIT License](LICENSE).

## Why Xalet Energy

Any LLM can chat about your home. Xalet Energy is an advisor that runs inside Home Assistant and acts safely.

- **Runs on its own:** scheduled analysis that notifies you only when something new or materially changed shows up (on-demand Analyze too). Scheduled runs are coming soon ([issue #5](https://github.com/Xalet-Domotica/home-energy-agent/issues/5)).
- **Numbers you can trust:** kWh and euro figures use your own Energy Dashboard meters and tariff.
- **Local and private by default:** works with local Ollama or no LLM at all. The home scan keeps only allowlisted domains (`automation`, `binary_sensor`, `climate`, `number`, `sensor`, `switch`, `water_heater`) for proposals; `person`, `device_tracker`, `camera` and `calendar` domains are never sent. The inventory itself is never sent to a language model. Heating findings are part of the report, so their counts, hours and setpoints are sent to a configured model, which sees `thermostat Z1` and not the entity id. See [Home inventory](home_energy_agent/DOCS.md#home-inventory) for what the filter drops and what can still get through.
- **Closes the loop safely:** proposes automations you approve with one click after you turn on `allow_automation_apply`, checked by policy and constraints, with rollback.

## Vision

Xalet Energy should take every problem all the way to a fix: **problem → diagnosis → recommended fix → your approval → safe apply with rollback.** It would find a problem, explain its cause with evidence, and show you the exact change it proposes. Only after you approve it would the add-on back up the current state, apply the change and verify it, leaving you a one-click rollback.

For example, if a fixed-price helper has no price for 53 hours because Home Assistant no longer keeps its earlier history, the recommended fix could be to switch the Energy Dashboard to static prices.

Today, 0.7.0 creates automations after you approve them, if you turn on `allow_automation_apply`, and lets you disable or remove them. Data-quality findings stop at the symptom and give manual steps. Root-cause diagnosis and approvable configuration changes are planned in [issue #13](https://github.com/Xalet-Domotica/home-energy-agent/issues/13).

## Install the Home Assistant add-on

The add-on is the fastest way to use the advisor. It opens as an Ingress panel, discovers Energy Dashboard meters, and starts in deterministic mode so you can run a report before any LLM is configured.

[![Add the Xalet Energy repository to Home Assistant](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2FXalet-Domotica%2Fhome-energy-agent)

![Xalet Energy 0.7.0 on a phone in Home Assistant Ingress: choosing a model, then viewing the energy summary, an overnight heating finding and a heating proposal](docs/images/xalet-energy-demo.gif)

Manual install:

1. In Home Assistant, open **Settings → Apps → Install app → ⋮ → Repositories**.
2. Add `https://github.com/Xalet-Domotica/home-energy-agent`.
3. Install **Xalet Energy**, start it, and open the **Xalet Energy** panel.

Supervisor injects `SUPERVISOR_TOKEN`. You do not paste a long-lived access token. Full option notes live in [`home_energy_agent/DOCS.md`](home_energy_agent/DOCS.md).

## Choose how the advisor talks

Open the Ingress panel and use **Language model** to pick a provider, test it, and apply it for the current session. To keep the same choice after an add-on restart, save the matching values in **Add-on Options**.

### 1. Deterministic / No LLM (works out of the box)

Leave the provider on **Deterministic (No LLM)** and click **Run / Refresh Analysis**. You get headline metrics, findings, and sensor health from the last 7 days. Follow-up questions stay off.

This is the add-on default (`no_llm: true`).

### 2. Local Ollama

On the machine that runs Ollama:

```bash
# Listen on the LAN, not only on localhost
export OLLAMA_HOST=0.0.0.0
ollama serve
ollama pull llama3.2
```

If Ollama already runs as a service, set `OLLAMA_HOST=0.0.0.0` in that service environment and restart it. Then, in the Ingress UI:

1. Choose **Ollama (Local)**.
2. Enter the Ollama URL, for example `http://192.168.1.10:11434` or `http://192.168.1.10:11434/v1`.
3. Click **Test connection & detect models**. The UI lists the models installed on that host.
4. Pick a model, or type a name, then **Apply for this session**.
5. Run the analysis. Follow-up questions use the same model.

If the test fails, the UI reports a one-line diagnosis: unreachable host or port `11434`, a timeout, or a reminder to set `OLLAMA_HOST=0.0.0.0`.

To persist Ollama across restarts, set Add-on Options:

- `no_llm`: off
- `model`: `ollama:llama3.2` (or the model you detected)
- `ollama_base_url`: the same URL you tested

### 3. OpenAI or Anthropic (bring your own model)

1. Choose **OpenAI** or **Anthropic**.
2. Pick a common model or type a custom name (`gpt-4o-mini`, `claude-sonnet-4-5`, …).
3. If a key is already saved in Add-on Options or the environment, the UI says so. Leave the password field blank to keep using that key. Otherwise paste the key.
4. Click **Test connection**, then **Apply for this session**.
5. Run the analysis and ask follow-up questions.

Keys are never shown back in the page, logs, or error messages. To persist a cloud model, set `no_llm` off, `model` to `openai:…` or `anthropic:…`, and the matching API key in Add-on Options.

## What you get

- A 7-day summary of grid import, export, solar, self-consumption, and net cost.
- Deterministic findings such as overnight baseload, EV charging opportunities, and sensor gaps.
- [Heating findings](#heating) and setback proposals from the last 7 complete days of thermostat history (web panel only).
- Optional plain-language explanation and follow-up questions once a model is applied.
- English or Spanish in the UI and reports.

The add-on maps meters from the Energy Dashboard when `auto_discover` is on, then looks up a battery percent sensor and a single high-confidence EV charger meter. Turn on `demo` to try the panel without live sensors. Set `ev_charger_entity` or `battery_soc_entity` in Add-on Options to override those sensors, or when more than one EV charger is found.

## Heating

In the web panel, **Run / Refresh Analysis** also reads your thermostats' history for the last 7 complete days, in a read-only request to Home Assistant. It keeps only the changes in mode, `hvac_action` and setpoint, up to the newest 10,000 history rows per thermostat, within 10 seconds. If that read fails or times out, the panel shows a warning and still returns the rest of the report.

- `overnight_heating`: at least 1.5 hours of heating on at least 3 nights (23:00–07:00). It can propose a night setback from 23:00 to 07:00, even if the heating is off when you run the analysis.
- `high_daytime_setpoint`: a setpoint of at least 21.5 °C in `heat` mode for at least 2 hours during the day (07:00–23:00) on at least 3 days. It can propose lowering the setpoint by 1 °C at 09:00 and restoring it at 17:00.
- If the home has exactly one gas meter, heating cards also show its **total gas** use in m³ over the same days, which is not only heating.

Heating findings give hours, counts and setpoints, with no kWh or euro figure. When an automation cannot be offered, the card gives manual steps instead. If a model writes heating hours, counts or setpoints that differ from the engine's, it is asked once more with the exact figures; if it is still wrong, the engine's sentence replaces them. See [Heating findings](home_energy_agent/DOCS.md#heating-findings) for the requirements and limits. The `energy-advisor analyze` command does not include heating findings.

## Roadmap

`v0.7.0` covers electricity, solar, battery `%`, and EV charging in `EUR`, plus heating analysis in the web panel. See the [changelog](home_energy_agent/CHANGELOG.md). Next up: **Multi-currency**, a **Gas + Hybrid Gas-vs-AC Heat-Pump advisor**, and **Tomorrow's Savings Plan**. Open a [GitHub issue](https://github.com/Xalet-Domotica/home-energy-agent/issues) for the tariffs, inverters, and EV chargers you want supported.

## Standalone Docker

The root `Dockerfile` is for people who run the advisor outside the add-on store. With no extra arguments it analyses the built-in demo home without an LLM or any secret.

```bash
docker build -t home-energy-agent .
docker run --rm home-energy-agent
docker run --rm -p 8099:8099 home-energy-agent serve --demo --no-llm --host 0.0.0.0 --port 8099
```

In a container, your browser's requests do not come from loopback, so the `/api/proposals` routes (the managed list, history and action buttons) answer 403 until you pass `--write-client` with the address the container sees, often the Docker bridge gateway such as `172.17.0.1`. The web UI has no login, and anyone who reaches the port from an allowed address can approve: publish it as `-p 127.0.0.1:8099:8099`. `/api/analyze` and `/api/llm/*` are not restricted by address. Actions also need `--events-db` on a path the container user can write.

Live analysis needs Home Assistant credentials:

```bash
docker run --rm \
  -e HA_URL -e HA_TOKEN \
  -e ENERGY_ADVISOR_TIMEZONE=Europe/Madrid \
  -v "$PWD/config.yaml:/config.yaml:ro" \
  home-energy-agent analyze --config /config.yaml --no-llm
```

## Command line

Requires Python 3.11 or newer. The demo path needs no Home Assistant token and no LLM key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
energy-advisor analyze --demo --no-llm
```

The same command works as `python -m energy_advisor analyze --demo --no-llm`.

### Live Home Assistant

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...   # long-lived access token; never put this in YAML
energy-advisor analyze --config config.yaml --no-llm --days 7 --timezone Europe/Madrid
```

`HA_URL` and `HA_TOKEN` are read from the environment. Inside the add-on, `SUPERVISOR_TOKEN` is enough. The report only calls `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`. For heating findings, the web UI also reads climate history and, with one gas meter, that meter's history through the same history call; with `--config` it lists the climate entities with one more read of the entity registry and `GET /api/states`. With live data, the web UI also reads the entity registry and `GET /api/states` to prepare proposals, and, when there are automation proposals, sends the read-only WebSocket command `search/related` for each entity they would act on.

Copy `config.example.yaml` to `config.yaml` (gitignored) when you want a manual entity map. Secrets never belong in YAML.

### Energy Dashboard auto-discovery

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...
energy-advisor discover > config.yaml
energy-advisor analyze --auto-discover --no-llm --days 7 --timezone Europe/Madrid
```

Discovery sends the read-only WebSocket commands `energy/get_prefs`, `config/entity_registry/list`, and `config/device_registry/list`, and may `GET /api/states`. It does not send `search/related`; only the web UI does. `HA_TOKEN` is never printed.

### Language-model CLI

`--model` accepts `ollama:<model>`, `openai:<model>`, or `anthropic:<model>`. When it is omitted, `ENERGY_ADVISOR_MODEL` is used.

```bash
energy-advisor analyze --demo --model ollama:llama3.2

export OPENAI_API_KEY=...
energy-advisor analyze --config config.yaml --model openai:gpt-4o-mini --timezone Europe/Madrid

export ANTHROPIC_API_KEY=...
energy-advisor analyze --config config.yaml --model anthropic:claude-sonnet-4-5 --language es
```

Ollama uses `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`). Cloud keys come from `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

### Local web UI

```bash
energy-advisor serve --demo --no-llm
```

Open `http://127.0.0.1:8099/`. The same **Language model** panel can configure and test Ollama, OpenAI, or Anthropic. Pass `--host 0.0.0.0` in Docker. The page calls relative paths such as `./api/analyze`, and the server honours `X-Ingress-Path`.

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...
energy-advisor serve --auto-discover --host 0.0.0.0 --timezone Europe/Madrid
```

The web server changes Home Assistant only through the **Approve**, **Disable** and **Remove** routes, and never returns `HA_TOKEN` or LLM API keys. Approve also needs `--allow-automation-apply`, and all three need `--events-db` and, for Home Assistant, a token of an administrator.

`/api/analyze` returns a policy outcome and safety-check results with each proposal. The cards show their reasons, and `allowed` or `none_found` do not prove that a proposal is safe or free of conflicts. See [Policy and safety checks](home_energy_agent/DOCS.md#policy-and-safety-checks). `serve` takes these related flags:

- `--allow-automation-apply` marks automation proposals that pass the policy as `approval_required` instead of `proposal_only`, so that the card offers **Approve** when the safety checks also allow it.
- `--protected-entity GLOB` adds to the entities no proposal may target. Repeat for more than one.
- `--write-client IP` lets one more address call the `/api/proposals` routes, besides `127.0.0.1` and `::1`. Repeat for more than one.
- `--events-db PATH` records proposals and decisions in a local SQLite event log. There is no default path and no environment variable, the parent directory must already exist, and it cannot be combined with `--demo`. The rows hold entity ids, which can include room names, but no friendly names.

## How the engine stays honest

All kWh and euro math lives in plain Python (`energy_advisor.engine`). The same readings and tariff always produce the same summary. `timestamp.hour` on each reading is the local hour used for time-of-use prices. When `start` is timezone-aware, `HomeAssistantClient` converts Home Assistant timestamps into that zone before it builds hourly points.

Dynamic prices: set `tariff.kind: sensor` and `import_price_entity` to a Home Assistant price sensor. Each hour uses the time-weighted average of the prices in effect during that hour. Common units (`EUR/kWh`, `€/kWh`, `c€/kWh`, `cent/kWh`, `USD/kWh`, `GBP/kWh`, `p/kWh`) convert to a per-kWh `Decimal`. There is no currency conversion. A missing or unavailable price is a data gap, never `0`.

JSON output keeps exact `Decimal` strings:

```bash
energy-advisor analyze --demo --no-llm --format json
```

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,evals]"
ruff check .
pytest
```

### Offline evals

These runs need no API key. Inspect uses `mockllm/model`; the task solver runs the offline `FunctionModel`.

```bash
inspect eval evals/energy_advisor_eval.py --model mockllm/model --display plain
```

### Real-model evals

Ollama needs a local server. Cloud models need `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

```bash
inspect eval evals/energy_advisor_eval.py --model ollama/llama3.2
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=ollama:llama3.2
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=openai:gpt-4o-mini
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=anthropic:claude-sonnet-4-5
```

GitHub Actions runs the same Ollama command on pull requests that touch the advisor, engine, or evals, and on demand from **Ollama evals**. The default model is `llama3.2`. Download the `eval-logs` artifact and open a `.eval` file with `inspect view`.

## License

MIT. See [LICENSE](LICENSE). Copyright 2026 Xalet-Domotica / Javier Contreras.
