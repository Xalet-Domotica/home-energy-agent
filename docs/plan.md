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

---

## 2. Core Safety Principle & Architectural Blocks

```text
Inventory (+ Privacy Filter)
   -> Proposal Engine (deterministic + LLM explanation)
   -> Policy Engine (authorization: allowed domains/services)
   -> Constraint Engine (domain invariants: bounds, live entities, conflicts)
   -> Event Store (append-only SQLite + optimistic concurrency)
   -> Action Gateway (SHA-256 payload digest + Human Approve)
   -> Home Assistant Write API (opt-in, xalet_energy_ prefix, 1-click rollback)
```

### Core Agent Safety Architecture Blocks

| Block | Role in Xalet Energy | Concrete Implementation |
|---|---|---|
| **1. Event store & concurrency** | **Included (`events/`)** | Append-only SQLite event log (`/data/events.db`) recording `proposal_created`, `proposal_approved`, `proposal_rejected`, `automation_applied`, `automation_disabled`, `automation_removed`, with an optimistic concurrency `version` check so double-clicks or concurrent scans never apply an automation twice, plus an optional hash chain for tamper-evident auditability. |
| **2. Signed agent events & approval chains** | **Included (`gateway/`)** | **Action Gateway** is the sole writer to Home Assistant. The LLM never receives HA write tools. Every automation proposal carries a SHA-256 digest of its exact `automation_spec` payload. Clicking **Approve** binds the user's approval event to that exact digest; the gateway re-verifies the digest before calling HA. Sensor names/states remain untrusted data against prompt injection. |
| **3. Constraint engine** | **Included (`constraints/`)** | Deterministic domain invariants evaluated before approval and again right before apply: every referenced `entity_id` exists in live HA, temperature/power setpoints stay within safe bounds (e.g., climate 16–28 °C), protected entities (fridge, router, pool anti-freeze) cannot be turned off, and conflicts with existing HA automations are surfaced. |
| **4. Policy as code** | **Included (`policy/`)** | Pure-Python declarative policy evaluator reading `policy.yaml` (no Cerbos sidecar needed inside an HA add-on). Separates **authorization** ("which HA domains/services may the agent touch?", `allow_automation_apply`, protected entities) from **domain constraints** ("is 14 °C safe?"). |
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
│   ├── schema.py       # Policy model (allowed/denied domains & services, protected entities)
│   ├── evaluator.py    # Pure-Python allow/deny check (separate from domain constraints)
│   └── default_policy.yaml
├── constraints/        # Block 3 — Deterministic Constraint Engine (domain invariants)
│   ├── engine.py       # Runs all invariant checks; returns structured pass/fail reasons
│   ├── ha_invariants.py# Live entity existence, safe bounds, automation conflict check
│   └── prose_guards.py # Migrated polarity/output guards from agent/harness.py
├── events/             # Block 1 — Append-Only Event Store & Optimistic Concurrency
│   ├── models.py       # Typed ProposalEvent + hash-chain fields
│   └── store.py        # SQLite append-only store (/data/events.db) + expected_version check
├── gateway/            # Block 2 — Signed Action Gateway (sole HA writer)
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
| **PR 2 — Policy Engine, Constraint Engine & SQLite Event Store** | Implement `policy/` (`default_policy.yaml` + evaluator + `allow_automation_apply: false` add-on option), `constraints/ha_invariants.py` (live entity existence, safe bounds, protected entities, conflict detection), and `events/store.py` (append-only SQLite log with optimistic concurrency `expected_version`). Verify HA write-API auth in a small spike. | Full unit test coverage on policy allow/deny, constraint violations, and concurrent approve race conditions. |
| **PR 3 — Signed Action Gateway & 1-Click Approve / Rollback UI** | Implement `gateway/digest.py` + `gateway/executor.py` (re-checks policy, constraints, payload SHA-256 digest, and `expected_version` before calling HA). Add gated write methods in `ha_client.py` (`xalet_energy_` prefix only) and wire `/api/proposals/<id>/approve`, `reject`, `disable`, and `remove` in Ingress UI with audit history view. | 1-click **Approve & Apply** creates and reloads the automation in HA with zero manual YAML copy-paste, plus 1-click **Disable / Remove** rollback. |
| **PR 4 — Expanded Automation Library & Ask Integration** | Expand deterministic automation templates (EV solar/off-peak charging, overnight standby plug shutoff, climate/AC setback, hybrid heating cost switch) and let Ask explain or suggest adjustments to a pending proposal before the user approves it. | Community-ready library of safe, high-value automations across diverse HA setups. |

---

## 5. Unverified Assumptions to Confirm Before PR 2 / PR 3

1. **Supervisor token write permissions:** Confirm whether `SUPERVISOR_TOKEN` with `homeassistant_api: true` is permitted to call `POST/DELETE /core/api/config/automation/config/<id>` and `POST /core/api/services/automation/reload` directly on HA Core, or whether HA requires a user long-lived access token / WebSocket API.
2. **Non-UI `automations.yaml` setups:** Standard HAOS includes `automation: !include automations.yaml`, which `config/automation/config` writes to. Custom YAML-only HA setups may reject config API writes—the gateway must detect that error cleanly and fall back to a "Copy YAML" flow with a clear message.
3. **Conflict handling with existing automations:** Default to surfacing any existing user automation targeting the same `entity_id` as a visible warning in the constraint check / proposal card so the human makes the final call.
