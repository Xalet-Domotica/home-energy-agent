# Xalet Energy — Full-Sensor Scanning & Human-Approved Automations Plan

**Repository:** `Xalet-Domotica/home-energy-agent`  
**Date:** 2026-12-27  
**Status:** Architecture & Milestone Plan (refactor-first, pre-implementation)

---

## 1. Goal

Extend `Xalet Energy` so the agent can:
1. Scan **all relevant Home Assistant sensors and controllable devices** (not only the current 5 electricity roles), with deterministic privacy filtering at the boundary.
2. Propose concrete improvements split into two categories:
   - **Manual actions** (behavior changes, thermostat schedules, tariff/setup fixes, standby checks).
   - **Home Assistant automations** (ready-to-apply automations referencing the user's real `entity_id`s).
3. Apply approved automations **automatically without manual YAML copy-paste**, while enforcing a **strict human-in-the-loop approval gate** and production-grade agent safety architecture.
4. Use a capable LLM as an untrusted opportunity and proposal layer ([issue #3](https://github.com/Xalet-Domotica/home-energy-agent/issues/3)). Deterministic code remains the feature/math floor and safety verifier, and the guaranteed baseline for `no_llm` and small local Ollama models. Human approval is always required.

**Vision (planned):** the agent goes from a problem, to diagnosis, to a recommended fix, to human approval, to safe implementation (backup, apply, verify, one-click rollback). The first step is diagnosing data-quality findings and proposing config changes ([issue #13](https://github.com/Xalet-Domotica/home-energy-agent/issues/13)).

### Value proposition

Any LLM can chat about your home. Xalet Energy is an advisor that runs inside Home Assistant and acts safely.

The four pillars are in [Why Xalet Energy](../README.md#why-xalet-energy).

Generic AI analysis of HA data is a commodity (e.g. any LLM via the HA MCP server); the differentiators are unattended runs, deterministic figures, local-first privacy and safe approved actions.

---

## 2. Core Safety Principle & Architectural Blocks

```text
Inventory (+ Privacy Filter)
   -> Proposal Engine (deterministic floor + LLM explanation & untrusted proposals)
   -> Policy Engine (authorization: allowed domains/services)
   -> Constraint Engine (domain invariants: bounds, live entities, conflicts)
   -> Event Store (append-only SQLite + optimistic concurrency)
   -> Action Gateway (SHA-256 payload digest + Human Approve)
   -> Home Assistant Write API (opt-in, xalet_energy_ prefix, 1-click rollback)
```

### Core Agent Safety Architecture Blocks

| Block | Role in Xalet Energy | Concrete Implementation |
|---|---|---|
| **1. Event store & concurrency** | **Included (`events/`)** | Append-only SQLite event log (`/data/events.db`) with an optimistic concurrency `version` check and a hash chain that finds accidental edits (it has no key, so it is not tamper-proof). PR 2 records `proposal_created`; PR 3 adds `proposal_approved`, `proposal_rejected`, `automation_applied`, `automation_apply_failed`, `automation_rollback_failed`, `automation_disabled` and `automation_removed`, so double-clicks or concurrent requests never apply an automation twice. |
| **2. Digest-bound approvals** | **Included (`gateway/`)** | **Action Gateway** is the sole writer to Home Assistant. The LLM never receives HA write tools. Every automation proposal carries a SHA-256 digest of the config ids and the exact configs to be sent. The digest has no key, so it is not a signature. The approval event records that digest, and the gateway recomputes it before calling HA. Sensor names/states remain untrusted data against prompt injection. |
| **3. Constraint engine** | **Included (`constraints/`)** | Deterministic domain invariants evaluated on every proposal, and again in PR 3 right before apply: every referenced `entity_id` is in the scanned home inventory and reporting, climate setpoints stay within safe bounds (16–28 °C), and related HA automations are surfaced as warnings. |
| **4. Policy as code** | **Included (`policy/`)** | Pure-Python declarative policy evaluator reading `default_policy.yaml` (no Cerbos sidecar needed inside an HA add-on). Separates **authorization** ("which HA domains/services may the agent touch?", `allow_automation_apply`, protected entities that no action may target, such as a fridge, router or anti-freeze switch) from **domain constraints** ("is 14 °C safe?"). |
| **5. Sandboxing & PII vault** | **Partial (`inventory/privacy.py`)** | Deterministic privacy filter at the inventory boundary strips `person.*`, `device_tracker.*`, GPS coordinates, calendars, and secrets before any snapshot reaches cloud LLMs (OpenAI/Anthropic). No code sandbox is needed because the agent never executes generated code—only validated HA automation specs. |
| **6. Multi-tenancy & RLS** | **Intentionally skipped** | A local Home Assistant add-on serves 1 home (1 tenant). Running Postgres + RLS inside the add-on would waste RAM on Raspberry Pi / mini-PC hardware for zero user benefit. Only revisit if Xalet later adds a hosted multi-home cloud backend. |

---

## 3. Target Subdomain Package Layout (`src/energy_advisor/`)

Refactor the codebase into explicit subdomains *before* adding new features, keeping existing modules working and all 335+ tests green:

```text
src/energy_advisor/
├── inventory/          # Block 5 (privacy boundary) + full-sensor discovery
│   ├── discovery.py    # Discovery orchestration (split from the 52 KB discovery.py)
│   ├── transport.py    # Read-only WebSocket/REST reads + secret redaction
│   ├── energy_prefs.py # Energy Dashboard prefs -> advisor config/YAML
│   ├── models.py       # DiscoveryResult + DiscoveryError
│   ├── classifier.py   # EV/battery heuristics; PR 1 adds domain/device_class/unit grouping
│   └── privacy.py      # Deterministic PII/secret filter (strips person.*, GPS, tokens)
├── engine/             # Existing deterministic calculators, detectors, & Proposal models
│   ├── detectors.py
│   ├── proposals.py    # Unified Proposal (kind: "manual" | "automation") + templates
│   └── ...
├── policy/             # Block 4 — Declarative Policy-as-Code (authorization)
│   ├── schema.py       # Policy model (allowed actions, protected entities)
│   ├── evaluator.py    # Pure-Python allow/deny check (separate from domain constraints)
│   └── default_policy.yaml
├── constraints/        # Block 3 — Deterministic Constraint Engine (domain invariants)
│   ├── engine.py       # Entity, setpoint and related-automation checks, and their runner
│   └── prose_guards.py # Migrated polarity/output guards from agent/harness.py
├── events/             # Block 1 — Append-Only Event Store & Optimistic Concurrency
│   ├── models.py       # Typed ProposalEvent + hash-chain fields
│   └── store.py        # SQLite append-only store (/data/events.db) + expected_version check
├── gateway/            # Block 2 — Action Gateway (sole HA writer)
│   ├── digest.py       # Canonical JSON + SHA-256 payload digest for approval binding
│   └── executor.py     # Verifies policy + constraints + digest + version -> calls HA write API
├── agent/              # Existing LLM harness (read-only; explains & proposes, never writes)
├── ha_client.py        # HA Supervisor REST client (read endpoints + gated write endpoints)
└── web/                # Ingress UI + API endpoints (/api/proposals/*)
```

---

## 4. Refactor-First Milestone PR Roadmap

| PR | Scope | Outcome & Verification |
|---|---|---|
| **PR 0 — Subdomain Refactor (zero behavior change)** | Split the 52 KB `discovery.py` into `inventory/` (`models.py`, `transport.py`, `energy_prefs.py`, `classifier.py`, `discovery.py`) and move the existing safety/polarity guards into `constraints/prose_guards.py`. `energy_advisor.discovery` stays as a re-export shim. No speculative dead code: `policy/`, `events/`, `gateway/` and the typed contracts (`Proposal`, `PolicyDecision`, `ConstraintResult`, `ProposalEvent`) arrive with their first consumer in PR 1–3. | All 335 existing tests pass, with only the pinned add-on version and Ollama eval trigger list updated; zero user-facing regressions; clean architecture ready for PR 1–4. |
| **PR 1 — Full-Sensor Inventory, Privacy Filter & Proposal Previews (read-only)** | Extend `inventory/classifier.py` and add `inventory/privacy.py` to scan all relevant HA domains (`sensor`, `binary_sensor`, `climate`, `switch`, `water_heater`, `number`, `automation`), filter out PII/noise, and generate typed `Proposal` objects (`manual` vs. `automation`) in `engine/proposals.py`. Render previews (plain-English triggers/actions + expandable YAML) in Ingress UI. | Zero HA writes; full-sensor scan works on real HA instances without bloating Ollama prompts. |
| **PR 2 — Policy Engine, Constraint Engine & SQLite Event Store** | Implement `policy/` (`default_policy.yaml` + evaluator + `allow_automation_apply: false` add-on option), `constraints/engine.py` (entity availability, safe bounds, related-automation conflicts), and `events/store.py` (append-only SQLite log with optimistic concurrency `expected_version`). Verify HA write-API auth in a small spike. | Full unit test coverage on policy allow/deny, constraint violations, and concurrent event-store appends (concurrent approval is tested in PR 3). |
| **PR 3 — Action Gateway & 1-Click Approve / Rollback UI** | Implement `gateway/digest.py` + `gateway/executor.py` (re-checks policy, constraints, payload SHA-256 digest, and `expected_version` before calling HA). Add gated write methods in `ha_client.py` (`xalet_energy_` prefix only) and wire `/api/proposals/<id>/approve`, `reject`, `disable`, and `remove` in Ingress UI with audit history view. | 1-click **Approve & Apply** creates and reloads the automation in HA with zero manual YAML copy-paste, plus 1-click **Disable / Remove** rollback. |
| **PR 4 — Expanded Automation Library & Ask Integration** | Expand deterministic automation templates (EV solar/off-peak charging, overnight standby plug shutoff, climate/AC setback, hybrid heating cost switch) and let Ask explain or suggest adjustments to a pending proposal before the user approves it. Includes [issue #1](https://github.com/Xalet-Domotica/home-energy-agent/issues/1): 7-day climate history and heating, AC and gas detectors. | Community-ready library of safe, high-value automations across diverse HA setups. |
| **PR 5 — Scheduled Analysis & Notifications** | An in-process scheduler in the add-on runs the same Analyze pipeline (`off`/`daily`/`weekly`, configurable run time, default `off`), persists the last snapshot, diffs findings/proposals by stable id and notifies only on new or materially changed items via HA `persistent_notification` (optional `notify.<service>` mobile push). Notification writes go through `gateway/` after a `policy/` allowlist check. Read-only plus notifications; never applies automations; deterministic figures only in notification text; deterministic fallback if the LLM is unavailable; single-flight lock. On-demand Analyze stays. Includes [issue #5](https://github.com/Xalet-Domotica/home-energy-agent/issues/5). | The advisor watches the home unattended and speaks up only when something changes, with zero HA writes beyond notifications. |
| **Independent milestone: data diagnosis and config changes** | Give data-quality findings a deterministic diagnosis with evidence and timestamps, and add config change proposals (starting with static Energy Dashboard prices), shown as an exact before/after diff and applied only on Approve with backup, verify and rollback, behind `allow_automation_apply`. No backfilling and no guessing. Can start before PR 6; the LLM explains and ranks these results in PR 6 and PR 7 ([issue #3](https://github.com/Xalet-Domotica/home-energy-agent/issues/3)). Includes [issue #13](https://github.com/Xalet-Domotica/home-energy-agent/issues/13). | The engine diagnoses missing data without an LLM, and approved config changes can be rolled back in one click. |
| **PR 6 — LLM Opportunity Discovery (read-only habit & manual proposals)** | Feed the LLM a compact, privacy-safe feature summary of the home (building on PR 4's broader history + `SafeState`) so it discovers cross-entity energy-saving opportunities and proposes habit/consumption changes, labeled as AI-suggested by extending the existing `Proposal.source` Literal, guarded by `prose_guards` and evals, with zero HA write risk. Impact kWh/€ figures stay deterministic or are omitted; the LLM does not supply them. Replace the regex prose guards (`agent/heating_guard.py`, ~500 lines of EN/ES patterns added in PR 4a) with structured output: the LLM returns figure references (finding code + field) instead of free-text numbers, and deterministic code renders the sentences, so new languages or findings need no new regex. Includes [issue #3](https://github.com/Xalet-Domotica/home-energy-agent/issues/3). | AI-suggested habit and consumption proposals appear alongside deterministic findings; `no_llm` and small local Ollama models keep the deterministic baseline; zero HA writes. |
| **PR 7 — LLM Candidate Automations (via existing Action Gateway)** | Let the LLM emit structured candidate `AutomationProposal` objects (using typed templates rather than arbitrary raw YAML: the LLM selects a template and parameters, deterministic code builds the config) routed through the existing deterministic `policy/` -> `constraints/` -> `gateway/` -> 1-click approve/rollback pipeline. Includes [issue #3](https://github.com/Xalet-Domotica/home-energy-agent/issues/3). | LLM-proposed automations apply only after the same policy, constraint, digest, and human-approval checks as rule-based proposals, with 1-click rollback. |

---

## 5. Home Assistant Write Access: Findings and Open Assumptions

### Read from source (not tested on a live instance)

Read on 2026-12-27 from Home Assistant Core 2026.12.3 and Supervisor `main`.

- `GET`, `POST` and `DELETE` on `/api/config/automation/config/<id>` all require an admin user. The Supervisor's Home Assistant user is an admin, so add-on writes with `SUPERVISOR_TOKEN` should work today.
- Supervisor `main` is preparing to call Core as each add-on instead of as itself. That could remove admin access later.
- `POST` reloads the new automation itself, so no separate `automation/reload` call is needed.
- `POST` rewrites the whole `automations.yaml`. It also adds ids to entries that lack one, and probably drops comments.

### To test live before PR 3

Not yet done. The current list is [Manual live-HA verification](pr3-checklist.md#manual-live-ha-verification) in the PR 3 checklist.

1. **Supervisor token write permissions:** confirm that `POST` and `DELETE` work through the Supervisor proxy with `homeassistant_api: true`. A `GET` alone cannot prove that writes work.
2. **Non-UI `automations.yaml` setups:** the endpoint does not check that `automations.yaml` is included, so a custom YAML-only home could get "ok" with nothing loaded. The gateway must confirm that the automation entity appears, and otherwise fall back to a "Copy YAML" flow with a clear message.
3. **Conflict handling with existing automations:** default to surfacing any existing automation that targets the same `entity_id` as a visible warning, so the human makes the final call. `search/related` misses automations that target it through a device, area, label or group.

An optional read-only check: `GET /api/config/automation/config/xalet_energy_probe` should return 404 with admin access and 401 without. Never use a real id, because the reply is a full automation config.
