# Changelog

## 0.2.0

- Package the read-only energy advisor as a Home Assistant add-on with Ingress on port 8099.
- Auto-discover Energy Dashboard meters through the Supervisor Core proxy.
- Start in deterministic mode so the add-on boots before an LLM is configured.
- Publish multi-arch images to GHCR instead of building from a duplicated source tree.
