# Home Energy Advisor

This add-on runs the read-only energy advisor inside Home Assistant Ingress. It never calls Home Assistant services and never writes Energy Dashboard preferences.

The engine computes kilowatt-hours and euros. An optional language model only explains that summary.

## Install

1. Add this repository in **Settings → Add-ons → Add-on store → Repositories**.
2. Install **Home Energy Advisor**.
3. Start the add-on and open the **Energy Advisor** panel.

Supervisor injects `SUPERVISOR_TOKEN`. The add-on talks to Core through `http://supervisor/core` and does not need a long-lived access token.

Supervisor pulls `ghcr.io/xalet-domotica/home-energy-agent` for the `version` in `config.yaml`. Docker selects `linux/amd64` or `linux/arm64` from that multi-arch manifest. When this repository is made public, set the GHCR package to Public so installs can pull the image.

## Model setup in the Ingress UI

The panel starts in deterministic mode. Use **Language model** to configure and test a provider without a blind restart:

1. Choose **Deterministic (No LLM)**, **Ollama (Local)**, **OpenAI**, or **Anthropic**.
2. For Ollama, enter the base URL and click **Test connection & detect models**. The UI lists models from `GET /api/tags`. Both `http://host:11434` and `http://host:11434/v1` work. If the host is unreachable, set `OLLAMA_HOST=0.0.0.0` on the Ollama machine and allow port `11434`.
3. For OpenAI or Anthropic, pick a model and paste an API key only when the UI does not already report that a key is configured.
4. Click **Apply for this session**, then **Run / Refresh Analysis**.

Apply updates the current session immediately. The next **Run / Refresh Analysis** uses that provider. Follow-up questions use the applied mode once an analysis snapshot exists: applying Deterministic disables Ask, and applying a model enables Ask against the cached snapshot. To keep the same provider after an add-on restart, save the matching values in **Configuration**:

| UI choice | Add-on Options |
| --- | --- |
| Deterministic (No LLM) | `no_llm: true` |
| Ollama | `no_llm: false`, `model: ollama:<name>`, `ollama_base_url` |
| OpenAI | `no_llm: false`, `model: openai:<name>`, `openai_api_key` |
| Anthropic | `no_llm: false`, `model: anthropic:<name>`, `anthropic_api_key` |

API keys stay masked. They are never written to the add-on log or returned by the UI.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `auto_discover` | `true` | Map meters from the Energy Dashboard (`energy/get_prefs` only). |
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

Restart the add-on after saving options if you want those values to become the new startup defaults.

## Data sources

Leave `auto_discover` on when the Energy Dashboard already has a grid import meter and a price. Turn `demo` on to try the UI without live sensors. Set `config_path` only when you keep a custom advisor YAML in the Home Assistant configuration folder. That folder is mounted read-only at `/config`.

The Energy Dashboard does not label an EV charger, and a battery source may list only kWh charge or discharge meters. Keep auto-discovery on and set `ev_charger_entity` to the car's cumulative energy sensor, and `battery_soc_entity` to the battery percent sensor, when you have those meters.

## Read-only guarantee

The HTTP client only sends `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`. Discovery only sends the WebSocket command `energy/get_prefs`. `SUPERVISOR_TOKEN` and LLM API keys are stripped from logs and error messages.

## Help

Report issues at [https://github.com/Xalet-Domotica/home-energy-agent](https://github.com/Xalet-Domotica/home-energy-agent).
