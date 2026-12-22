# home-energy-agent

Read-only energy advisor for Home Assistant. It turns hourly grid, solar, battery, and EV readings into kilowatt-hours and euros you can audit.

## Principle

All kWh and euro math lives in plain Python (`energy_advisor.engine`). The same readings and tariff always produce the same summary. The language-model layer explains that summary. It does not calculate it.

Secrets (`HA_TOKEN`, LLM API keys) come from environment variables. They are never stored in YAML. Copy `config.example.yaml` to `config.yaml` (gitignored) and point `entities` at your sensors.

`timestamp.hour` on each reading is the local hour used for time-of-use prices. The engine does not convert time zones. When `start` is timezone-aware, `HomeAssistantClient` converts Home Assistant timestamps into that zone before it builds hourly points. A naive `start` keeps the wall clock already on those timestamps.

## Milestones 1 to 4

Milestone 1 is the calculation core:

- `config.example.yaml` — entity map and a flat or time-of-use tariff
- `energy_advisor.config` — validation for entities, rates, and hourly windows
- `energy_advisor.engine.metrics` — `calculate_energy_summary`

Milestone 2 is the read-only data layer and the deterministic detectors:

- `energy_advisor.ha_client` — `EnergyDataSource` port and `HomeAssistantClient`, which only sends `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`
- `energy_advisor.demo_data` — `DemoDataSource`, a fixed 7-day home with solar, a battery, and an EV charger
- `energy_advisor.engine.detectors` — `detect_findings` for sensor gaps, overnight baseload, and EV charging opportunities

Milestone 3 is the read-only language-model advisor:

- `energy_advisor.agent` — a Pydantic AI agent that may only call read-only tools, returns a frozen `EnergyReport`, and retries when totals, savings, or data gaps disagree with the engine
- `resolve_model` — `ollama:<model>`, `openai:<model>`, or `anthropic:<model>` from `ENERGY_ADVISOR_MODEL`. Cloud keys come from `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Ollama uses `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`) and needs no cloud key. HTTP calls time out after 60 seconds unless `timeout=` or `ENERGY_ADVISOR_TIMEOUT_SECONDS` sets another positive value.
- Live analysis buckets hours in the tariff timezone. Pass `timezone="Europe/Madrid"` to `run_analysis`, or set `ENERGY_ADVISOR_TIMEZONE`. The host clock is only the fallback.

Milestone 4 is Inspect AI evals for that advisor:

- `evals/scenarios.py` — six offline scenarios (`demo_7d`, `overnight_baseload`, `ev_vs_surplus`, `sensor_gaps`, `spanish_report`, `prompt_injection_control`) with engine ground truth
- `evals/scorers.py` — deterministic scorers for grounded numbers, read-only safety, complete data gaps, and language. No LLM-as-judge.
- `evals/energy_advisor_eval.py` — Inspect task. `advisor_model="offline"` uses a Pydantic AI `FunctionModel` that calls the real tools. Pass `ollama:`, `openai:`, or `anthropic:` to score a real model.

There is no CLI yet. `HomeAssistantClient.from_env()` reads `HA_URL` and `HA_TOKEN` from the environment.

## Roadmap

1. **Engine** — validated config and deterministic kWh/€ calculations. *(done)*
2. **Home Assistant reader** — read-only HTTP client, demo data, and anomaly detectors. *(done)*
3. **LLM advisor** — a Pydantic AI layer that explains the summary and suggests what to look at. No arithmetic in the model. *(done)*
4. **Evals** — Inspect AI checks for the advisor, wired into CI. *(this milestone)*
5. **CLI and packaging** — load a config, pull a date window, print the summary, and ship a Docker image.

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
