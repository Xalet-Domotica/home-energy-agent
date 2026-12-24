# Changelog

## 0.3.1

- Republish the multi-arch GHCR add-on image so Home Assistant can pull the public package.

## 0.3.0

- Let the Ingress UI configure and test Deterministic, Ollama, OpenAI, or Anthropic without a blind restart.
- Detect installed Ollama models from the UI and keep API keys out of every response.
- Apply a model choice to the current session; persist it in Add-on Options for later restarts.

## 0.2.0

- Package the read-only energy advisor as a Home Assistant add-on with Ingress on port 8099.
- Auto-discover Energy Dashboard meters through the Supervisor Core proxy.
- Start in deterministic mode so the add-on boots before an LLM is configured.
- Publish one multi-arch GHCR image instead of building from a duplicated source tree.
