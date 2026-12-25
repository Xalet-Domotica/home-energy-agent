# Changelog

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
