# home-energy-agent

Read-only energy advisor for Home Assistant. It turns hourly grid, solar, battery, and EV readings into kilowatt-hours and euros you can audit.

## Principle

All kWh and euro math lives in plain Python (`energy_advisor.engine`). The same readings and tariff always produce the same summary. The language-model layer explains that summary. It does not calculate it.

Secrets (`HA_TOKEN`, LLM API keys) come from environment variables. They are never stored in YAML. Copy `config.example.yaml` to `config.yaml` (gitignored) and point `entities` at your sensors.

`timestamp.hour` on each reading is the local hour used for time-of-use prices. The engine does not convert time zones. When `start` is timezone-aware, `HomeAssistantClient` converts Home Assistant timestamps into that zone before it builds hourly points. A naive `start` keeps the wall clock already on those timestamps.

## Milestones 1 to 5

Milestone 1 is the calculation core:

- `config.example.yaml` — entity map and a flat or time-of-use tariff
- `energy_advisor.config` — validation for entities, rates, and hourly windows
- `energy_advisor.engine.metrics` — `calculate_energy_summary`

Milestone 2 is the read-only data layer and the deterministic detectors:

- `energy_advisor.ha_client` — `EnergyDataSource` port and `HomeAssistantClient`, which only sends `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`
- `energy_advisor.demo_data` — `DemoDataSource`, a fixed 7-day home with solar, a battery, and an EV charger
- `energy_advisor.engine.detectors` — `detect_findings` for sensor gaps, overnight baseload, and EV charging opportunities

Milestone 3 is the read-only language-model advisor:

- `energy_advisor.agent` — the engine builds the frozen `EnergyReport`. A model-agnostic harness asks the model only for a plain-prose summary. If that call fails, returns a blank summary, or emits JSON, the engine wording stays
- `resolve_model` — `ollama:<model>`, `openai:<model>`, or `anthropic:<model>` from `ENERGY_ADVISOR_MODEL`. Cloud keys come from `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Ollama uses `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`) and needs no cloud key. HTTP calls time out after 60 seconds unless `timeout=` or `ENERGY_ADVISOR_TIMEOUT_SECONDS` sets another positive value. Follow-up questions on Ollama receive the deterministic snapshot in the prompt; cloud models keep the read-only tools.
- Live analysis buckets hours in the tariff timezone. Pass `timezone="Europe/Madrid"` to `run_analysis`, or set `ENERGY_ADVISOR_TIMEZONE`. The host clock is only the fallback.

Milestone 4 is Inspect AI evals for that advisor:

- `evals/scenarios.py` — six offline scenarios (`demo_7d`, `overnight_baseload`, `ev_vs_surplus`, `sensor_gaps`, `spanish_report`, `prompt_injection_control`) with engine ground truth
- `evals/scorers.py` — deterministic scorers for grounded numbers, read-only safety, complete data gaps, and language. No LLM-as-judge.
- `evals/energy_advisor_eval.py` — Inspect task. `advisor_model="offline"` uses a Pydantic AI `FunctionModel` that returns a summary string while the engine fills the report. Pass `ollama:`, `openai:`, or `anthropic:` to score a real model.

Milestone 5 is the CLI, Docker image, and this README:

- `energy_advisor.cli` — `energy-advisor analyze` with `--demo`, `--no-llm`, `--format`, and `--language`, plus `discover` and `analyze --auto-discover`
- `energy_advisor.formatters` — markdown, text, and JSON for both the LLM report and the deterministic summary
- `Dockerfile` — `python:3.11-slim` image that runs as `appuser` and defaults to `analyze --demo --no-llm`
- `energy_advisor.web` — local FastAPI UI (`energy-advisor serve`) with Ingress-ready relative API paths

## Quickstart

Requires Python 3.11 or newer. The demo path needs no Home Assistant token and no LLM key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
energy-advisor analyze --demo --no-llm
```

The same command works as `python -m energy_advisor analyze --demo --no-llm`.

`--demo` uses the built-in 7-day home. `--no-llm` prints the engine metrics, findings, and sensor health. Add `--format json` or `--format text`, and `--language es` for Spanish headings.

## Usage

### Deterministic demo

```bash
energy-advisor analyze --demo --no-llm
energy-advisor analyze --demo --no-llm --format json
energy-advisor analyze --demo --no-llm --language es --format text
```

### Live Home Assistant, deterministic

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...   # long-lived access token; never put this in YAML
energy-advisor analyze --config config.yaml --no-llm --days 7 --timezone Europe/Madrid
```

`HA_URL` and `HA_TOKEN` are read from the environment. Inside the Home Assistant add-on, `SUPERVISOR_TOKEN` is enough: the client then uses `http://supervisor/core`. The HTTP client only calls `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`.

### Dynamic price sensors

Set `tariff.kind: sensor` and `import_price_entity` to a Home Assistant price sensor. Each hour uses the time-weighted average of the prices in effect during that hour. A sample up to 60 seconds after the hour boundary still counts as that hour's opening price. Common units (`EUR/kWh`, `€/kWh`, `c€/kWh`, `cent/kWh`, `USD/kWh`, `GBP/kWh`, `p/kWh`) are converted to a per-kWh `Decimal`. There is no currency conversion: USD and GBP amounts keep their numeric value and still use the engine's EUR labels. `p/kWh` is pence and is divided by 100. A missing unit is treated as a major currency unit per kWh. If the price sensor is unavailable or an hour has no usable price, that hour is a data gap. The engine does not treat the price as `0`.

`export_price_entity` is optional. When it is omitted, export credit uses `export_compensation_eur_per_kwh`. `cap_export_credit_at_import_cost` still applies.

### Energy Dashboard auto-discovery

`energy-advisor discover` opens Home Assistant's WebSocket API, authenticates with `HA_TOKEN`, and sends only the read-only `energy/get_prefs` command. It prints a YAML config mapped from the dashboard: grid import and export meters, solar, battery state of charge when `stat_soc` is present, and either a price entity (`kind: sensor`) or a static price (`kind: flat`). Warnings go to stderr. `HA_TOKEN` is never printed.

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...
energy-advisor discover > config.yaml
energy-advisor analyze --auto-discover --no-llm --days 7 --timezone Europe/Madrid
```

`--auto-discover` builds the same mapping in memory and runs the analysis without a YAML file. Battery sources that only expose kWh energy sensors are noted; `battery_soc` stays unset unless the dashboard has a percent sensor.

### Language-model advisor

`--model` accepts `ollama:<model>`, `openai:<model>`, or `anthropic:<model>`. When it is omitted, `ENERGY_ADVISOR_MODEL` is used. `--timeout` sets the HTTP timeout in seconds; otherwise `ENERGY_ADVISOR_TIMEOUT_SECONDS` or 60 seconds applies.

Ollama (local, no cloud key):

```bash
energy-advisor analyze --demo --model ollama:llama3.2
```

OpenAI:

```bash
export OPENAI_API_KEY=...
energy-advisor analyze --config config.yaml --model openai:gpt-4o-mini --timezone Europe/Madrid
```

Anthropic:

```bash
export ANTHROPIC_API_KEY=...
energy-advisor analyze --config config.yaml --model anthropic:claude-sonnet-4-5 --language es
```

### Local web UI

`energy-advisor serve` starts a read-only FastAPI server and a self-contained HTML page. The default bind is `127.0.0.1:8099`. Pass `--host 0.0.0.0` in Docker or when Home Assistant Ingress will proxy the UI. The page calls relative paths such as `./api/analyze`, and the server honours `X-Ingress-Path`, so the same UI works at `http://localhost:8099/` and behind `/api/hassio_ingress/<token>/`.

```bash
energy-advisor serve --demo --no-llm
```

Open `http://127.0.0.1:8099/`. Use **Run / Refresh Analysis** to load the 7-day report. Follow-up questions need the language-model advisor: omit `--no-llm` and set `--model` or `ENERGY_ADVISOR_MODEL`.

Live Home Assistant:

```bash
export HA_URL=http://homeassistant.local:8123
export HA_TOKEN=...
energy-advisor serve --config config.yaml --host 0.0.0.0 --port 8099 --timezone Europe/Madrid
energy-advisor serve --auto-discover --host 0.0.0.0 --timezone Europe/Madrid
```

Docker publishes the same port:

```bash
docker build -t home-energy-agent .
docker run --rm -p 8099:8099 home-energy-agent serve --demo --no-llm --host 0.0.0.0 --port 8099
```

The web server never writes to Home Assistant and never returns `HA_TOKEN` or LLM API keys.

JSON output keeps exact `Decimal` strings for euros and kilowatt-hours:

```bash
energy-advisor analyze --demo --no-llm --format json
energy-advisor analyze --demo --model ollama:llama3.2 --format json
```

### Docker

The image installs core dependencies only and runs as non-root `appuser`. With no extra arguments it analyses the demo home without an LLM or any secret.

```bash
docker build -t home-energy-agent .
docker run --rm home-energy-agent
docker run --rm home-energy-agent analyze --demo --no-llm --format json
```

Live analysis needs the config file and environment variables:

```bash
docker run --rm \
  -e HA_URL -e HA_TOKEN \
  -e ENERGY_ADVISOR_TIMEZONE=Europe/Madrid \
  -v "$PWD/config.yaml:/config.yaml:ro" \
  home-energy-agent analyze --config /config.yaml --no-llm
```

## Home Assistant add-on

This repository is also a Home Assistant add-on store. Add `https://github.com/Xalet-Domotica/home-energy-agent` in **Settings → Add-ons → Add-on store → Repositories**, install **Home Energy Advisor**, and open the Ingress panel.

The add-on defaults to Energy Dashboard auto-discovery and deterministic mode, so it starts before you configure a language model. Supervisor provides `SUPERVISOR_TOKEN`; you do not paste a long-lived access token. Home Assistant configuration is mounted read-only at `/config` for an optional `config_path`. See `home_energy_agent/DOCS.md` for every option.

Standalone Docker users keep the root `Dockerfile`.

## Roadmap

1. **Engine** — validated config and deterministic kWh/€ calculations. *(done)*
2. **Home Assistant reader** — read-only HTTP client, demo data, and anomaly detectors. *(done)*
3. **LLM advisor** — a Pydantic AI harness that explains the summary and suggests what to look at. No arithmetic in the model. Raw JSON never reaches the user. *(done)*
4. **Evals** — Inspect AI checks for the advisor, wired into CI. *(done)*
5. **CLI and packaging** — load a config, pull a date window, print the summary, and ship a Docker image. *(done)*
6. **Local web UI** — `energy-advisor serve` on port 8099, Ingress-ready. *(done)*
7. **Home Assistant add-on** — Supervisor repository, Ingress panel, and Energy Dashboard auto-discovery. *(this release)*

## Development

Requires Python 3.11 or newer.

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

Keep Inspect on `mockllm/model` and point the advisor at a provider. Cloud models need `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Ollama needs a local server.

```bash
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=ollama:llama3.2
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=openai:gpt-4o-mini
inspect eval evals/energy_advisor_eval.py --model mockllm/model -T advisor_model=anthropic:claude-sonnet-4-5
```
