# home-energy-agent

Read-only energy advisor for Home Assistant. It turns hourly grid, solar, battery, and EV readings into kilowatt-hours and euros you can audit.

## Principle

All kWh and euro math lives in plain Python (`energy_advisor.engine`). The same readings and tariff always produce the same summary. A later language-model layer may explain that summary. It does not calculate it.

Secrets (`HA_TOKEN`, LLM API keys) come from environment variables. They are never stored in YAML. Copy `config.example.yaml` to `config.yaml` (gitignored) and point `entities` at your sensors.

`timestamp.hour` on each reading is the local hour used for time-of-use prices. The engine does not convert time zones.

## Milestone 1

This milestone is the core only:

- `config.example.yaml` — entity map and a flat or time-of-use tariff
- `energy_advisor.config` — validation for entities, rates, and hourly windows
- `energy_advisor.engine.metrics` — `calculate_energy_summary`

There is no Home Assistant client, CLI, or language model yet.

## Roadmap

1. **Engine** — validated config and deterministic kWh/€ calculations. *(this release)*
2. **Home Assistant reader** — read-only HTTP client that loads hourly history into `HourlyEnergyPoint`.
3. **CLI** — load a config, pull a date window, and print the summary.
4. **LLM advisor** — a Pydantic AI layer that explains the summary and suggests what to look at. No arithmetic in the model.
5. **Evals and packaging** — Inspect AI checks for the advisor, and a Docker image for reproducible runs.

## Development

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest
```
