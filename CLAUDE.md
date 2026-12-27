# Xalet Energy (`home-energy-agent`)

Home Assistant add-on and deterministic energy advisor (`src/energy_advisor/`, Python 3.11+).
Public display name: **Xalet Energy**. Keep technical IDs stable (`slug: home_energy_agent`, package `energy_advisor`, CLI `energy-advisor`).

## Architecture & Source of Truth
- Read `docs/plan.md` before starting any PR 0–4 milestone work.
- Subdomain boundaries (strictly enforced):
  - `inventory/`: HA sensor/entity discovery, capability mapping, and `privacy.py` (strips PII, GPS/zone names, camera/person data before LLM calls).
  - `policy/`: declarative rules deciding what is read-only vs proposal-only vs blocked.
  - `constraints/`: pure deterministic safety, comfort, and math invariants (no HA network I/O, no LLM calls).
  - `events/`: append-only SQLite event log with optimistic concurrency (`expected_version`) and hash-chained audit trail.
  - `gateway/`: the **sole** writer to Home Assistant. Only executes `APPROVED` proposals after re-checking `policy/` and `constraints/`.
- **Default is read-only.** Never silently mutate Home Assistant state or automations.
- **Deterministic math first.** Never let an LLM invent energy/cost figures or override deterministic calculations.

## Commands (exact CI parity)
```bash
ruff check .
pytest
PYDANTIC_AI_NO_BANNER=1 PYDANTIC_AI_NO_VERSION_CHECK=1 inspect eval evals/energy_advisor_eval.py --model mockllm/model --display plain --log-dir logs
```

## Working Rules
- Small, focused milestone PRs (one milestone per PR; no drive-by rewrites).
- PR 0 is strictly behavior-preserving: keep all existing tests passing and avoid empty speculative shells.
- Code style: Python 3.11+, Ruff line-length 100 (`E`, `F`, `I`, `UP`), type hints on new public interfaces.
- Never commit secrets, `.env`, `config.yaml`, or `.claude/settings.local.json`.
- Before opening or merging any PR, run the `reviewer` subagent and fix every finding.
