# Home Energy Advisor

This add-on runs the read-only energy advisor inside Home Assistant Ingress. It never calls Home Assistant services and never writes Energy Dashboard preferences.

## Install

1. Add this repository in **Settings → Add-ons → Add-on store → Repositories**.
2. Install **Home Energy Advisor**.
3. Start the add-on and open the **Energy Advisor** panel.

Supervisor injects `SUPERVISOR_TOKEN`. The add-on talks to Core through `http://supervisor/core` and does not need a long-lived access token.

Supervisor pulls `ghcr.io/xalet-domotica/home-energy-agent` for the `version` in `config.yaml`. Docker selects `linux/amd64` or `linux/arm64` from that multi-arch manifest. When this repository is made public, set the GHCR package to Public so installs can pull the image.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `auto_discover` | `true` | Map meters from the Energy Dashboard (`energy/get_prefs` only). |
| `demo` | `false` | Use the built-in 7-day demo home. No Home Assistant reads. |
| `config_path` | unset | Optional YAML under the read-only Home Assistant config mount, for example `/config/energy-advisor.yaml`. When set, auto-discovery is skipped. |
| `no_llm` | `true` | Start in deterministic mode so the add-on boots before an LLM is configured. The UI can still request the advisor later if a model is set. |
| `model` | unset | `ollama:<model>`, `openai:<model>`, or `anthropic:<model>`. |
| `ollama_base_url` | unset | Ollama OpenAI-compatible URL. Use the host LAN address, for example `http://192.168.1.10:11434/v1`, or `http://<ollama-addon-hostname>:11434/v1` when Ollama runs as another add-on. |
| `openai_api_key` | unset | OpenAI key. Stored as a password option and never written to the log. |
| `anthropic_api_key` | unset | Anthropic key. Stored as a password option and never written to the log. |
| `timeout` | unset | LLM HTTP timeout in seconds. |
| `language` | `en` | `en` or `es`. |
| `timezone` | unset | IANA timezone for live hour buckets, for example `Europe/Madrid`. |

Restart the add-on after saving options.

## Data sources

Leave `auto_discover` on when the Energy Dashboard already has a grid import meter and a price. Turn `demo` on to try the UI without live sensors. Set `config_path` only when you keep a custom advisor YAML in the Home Assistant configuration folder. That folder is mounted read-only at `/config`.

## Read-only guarantee

The HTTP client only sends `GET /api/states/{entity_id}` and `GET /api/history/period/{start}`. Discovery only sends the WebSocket command `energy/get_prefs`. `SUPERVISOR_TOKEN` and LLM API keys are stripped from logs and error messages.

## Help

Report issues at [https://github.com/Xalet-Domotica/home-energy-agent](https://github.com/Xalet-Domotica/home-energy-agent).
