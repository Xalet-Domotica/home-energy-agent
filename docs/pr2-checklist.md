# PR 2 checklist: policy, constraints and event store

Implements the PR 2 row of [`plan.md`](plan.md). Branch: `feat/policy-constraints-events-pr2`.

## Scope

**In:** policy decisions, constraint checks, a local event log, and one new read-only Home Assistant read.

**Out (PR 3):** Home Assistant writes, `gateway/`, approve or reject routes, UI changes. `web/index.html` stays untouched.

**Decisions**

- Conflicts are read with the WebSocket command `search/related`. If it is unavailable the result is `unknown`. Full automation configs are never read.
- `/api/analyze` records `proposal_created`, at most once per `(proposal_id, payload_hash)`.
- Policy and constraint results appear in the `/api/analyze` JSON only.
- `events/store.py` uses WAL and `BEGIN IMMEDIATE`, so a stale `expected_version` always gives a version conflict.

**Changes to `plan.md`** (applied in item 10)

- Protected entities belong to `policy/` only. The plan lists them under both `policy/` and `constraints/`.
- `constraints/engine.py` holds the checks and their runner. There is no separate `ha_invariants.py`.

## Checklist

### 1. [x] Move the setpoint bounds to `constraints/`

Files: `constraints/engine.py` (new), `engine/proposals.py`

```python
SAFE_SETPOINT_MIN = 16.0
SAFE_SETPOINT_MAX = 28.0
```

- `proposals.py` imports these and drops `_MIN_SETPOINT` and `_MAX_SETPOINT`.

**Done when** the existing proposal tests pass unedited.

### 2. [x] Payload hash

File: `engine/proposals.py`

```python
def payload_hash(proposal: Proposal) -> str: ...
```

- SHA-256 of canonical JSON: sorted keys, compact separators, `allow_nan=False`.
- Covers `kind`, `code`, sorted `affected_entities`, and each automation's `to_ha_dict()` without `alias` and `description`. Removing the two text keys means any field added later is included by default.
- Leaves out title, summary, steps, evidence and impact, which change with the language or the analysis window.
- The docstring says this is **not** the PR 3 approval digest, which must cover the exact spec sent to Home Assistant, text included.

Tests (`tests/test_proposals.py`)

- `test_payload_hash_ignores_language_and_friendly_name`
- `test_payload_hash_changes_with_setpoint_time_action_and_condition`
- `test_payload_hash_ignores_evidence_and_impact`
- `test_payload_hash_covers_every_non_text_spec_field`

**Done when** English and Spanish runs of the demo home give equal hashes.

### 3. [x] Policy

Files: `policy/__init__.py`, `policy/schema.py`, `policy/evaluator.py`, `policy/default_policy.yaml` (all new), `pyproject.toml`

```python
class Policy(BaseModel):  # frozen, extra="forbid"
    allow_automation_apply: StrictBool = False
    allowed_actions: tuple[ActionName, ...]        # "domain.service"
    protected_entities: tuple[EntityPattern, ...]  # entity id globs

class PolicyReason(BaseModel):  # frozen, extra="forbid"
    code: Literal[
        "action_not_allowed", "entity_protected",
        "automation_apply_disabled", "evaluation_failed",
    ]
    subject: str = ""

class PolicyDecision(BaseModel):  # frozen, extra="forbid"
    outcome: Literal["read_only", "proposal_only", "approval_required", "blocked"]
    reasons: tuple[PolicyReason, ...] = ()

def load_default_policy(*, allow_automation_apply: bool = False) -> Policy: ...
def evaluate(proposal: Proposal, policy: Policy) -> PolicyDecision: ...
```

- Manual proposals are `read_only`.
- An action that is not listed, or an action on a protected entity, makes the whole proposal `blocked`.
- Otherwise the outcome is `proposal_only` with the flag off and `approval_required` with it on.
- `allowed_actions` holds the three template actions: `climate.set_temperature`, `switch.turn_on`, `switch.turn_off`.
- `protected_entities` defaults: `*.*fridge*`, `*.*freez*`, `*.*frigo*`, `*.*nevera*`, `*.*congelador*`, `*.*router*`, `*.*modem*`, `*.*antifreeze*`, `*.*anti_freeze*`, `*.*anticongel*`, `*.*refrigerad*`, `*.*refrigerator*`, `*.*frost*`, `*.*antihielo*`, `*.*anti_hielo*`, `*.*antihelada*`, `*.*anti_helada*`, `*.*enrutador*`.
- The flag is not in the YAML: its only source is the add-on option (item 7).
- `Proposal` is imported under `TYPE_CHECKING` only.
- Package data: `"energy_advisor.policy" = ["default_policy.yaml"]`. CI installs with `-e`, so without a test a missing entry would only show up in the Docker image.

Tests (`tests/test_policy.py`)

- `test_default_policy_allows_exactly_the_template_actions`
- `test_unlisted_action_is_blocked`
- `test_protected_entity_blocks_even_when_apply_is_allowed`
- `test_ev_switch_and_climate_are_not_protected`
- `test_flag_off_is_proposal_only_and_on_is_approval_required`
- `test_manual_proposal_is_read_only`
- `test_non_boolean_flag_is_rejected`
- `test_policy_yaml_is_declared_as_package_data`
- `test_importing_policy_loads_no_ha_or_model_modules`

**Done when** everything not listed is denied and the import test passes.

### 4. [x] Constraints

File: `constraints/engine.py`

```python
class ConstraintResult(BaseModel):  # frozen, extra="forbid"
    check: Literal["entity_available", "setpoint_bounds", "automation_conflict"]
    status: Literal["pass", "warn", "fail", "unknown"]
    code: Literal[
        "ok", "inventory_unavailable", "not_in_inventory", "not_reporting",
        "setpoint_out_of_range", "none_found", "related_automations",
        "related_unavailable",
    ]
    entity_id: str
    related: tuple[str, ...] = ()
    related_total: int = 0

class ConstraintReport(BaseModel):  # frozen, extra="forbid"
    results: tuple[ConstraintResult, ...] = ()

    @computed_field
    @property
    def verdict(self) -> Literal["allowed", "blocked", "unverified"]: ...

def run_constraints(
    proposal: Proposal,
    *,
    inventory: HomeInventory | None,
    related: Mapping[str, tuple[str, ...]],
) -> ConstraintReport: ...
```

- `verdict` is `blocked` if any result is `fail`, otherwise `unverified` if any is `unknown`, otherwise `allowed`. It is computed from the results, so a caller cannot set it.
- `warn` does not change the verdict. `unknown` does not block, but the proposal is not `allowed`.
- In `related`, a missing key means the entity was not checked (`unknown`). A key with `()` means it was checked and nothing was found (`none_found`).
- A related automation is a `warn`, because the person decides.
- `related` names only automations present in the privacy-filtered inventory. `related_total` counts all of them.
- `not_in_inventory` is a `fail`, but must not be described as "missing from Home Assistant": the privacy filter and `classify_states` both drop entities.
- `run_constraints` is the only public entry point. The individual checks are private, so no caller can run some and skip others.
- Manual proposals give no results and the verdict `allowed`.
- `Proposal` and `HomeInventory` are imported under `TYPE_CHECKING` only, because `inventory/models.py` imports `ha_client`.

Tests (`tests/test_constraints.py`)

- `test_available_target_passes`
- `test_target_outside_inventory_fails`
- `test_unavailable_target_fails`
- `test_missing_inventory_is_unknown`
- `test_setpoint_edges_pass_and_outside_fails` (16, 28, 15.9, 28.1)
- `test_related_automation_warns`
- `test_checked_without_related_is_none_found`
- `test_unchecked_entity_is_unknown_not_none_found`
- `test_filtered_automation_is_counted_not_named`
- `test_manual_proposal_has_no_results_and_is_allowed`
- `test_any_failed_check_blocks`
- `test_warnings_are_allowed_and_unknowns_are_unverified`
- `test_verdict_cannot_be_set_by_the_caller`
- `test_importing_constraints_loads_no_ha_or_model_modules`

**Done when** the function is pure and gives results in a fixed order.

### 5. [x] Read related automations

Files: `inventory/transport.py`, `inventory/discovery.py`, `demo_data.py`

```python
def _command(
    socket: JsonSocket, message_id: int, command: str, token: str, deadline: float,
    params: Mapping[str, str] | None = None,
) -> Any: ...

def _fetch_related_automations(
    base_url: str, token: str, entity_ids: Sequence[str], *,
    socket_factory: SocketFactory | None, timeout: float,
) -> dict[str, tuple[str, ...]]: ...

def read_related_automations_from_env(
    entity_ids: Sequence[str], *,
    socket_factory: SocketFactory | None = None, timeout: float = 3.0,
) -> dict[str, tuple[str, ...]]: ...

def demo_related_automations(entity_ids: Sequence[str]) -> dict[str, tuple[str, ...]]: ...
```

- Request: `{"type": "search/related", "item_type": "entity", "item_id": "<entity_id>"}`. Add the command to `_READ_ONLY_COMMANDS`.
- `params` must not be able to replace `id` or `type`.
- The reply also lists people, areas, devices, scripts and labels. Keep only the `automation` list, matched against `automation\.[a-z0-9_]+`, and drop the rest inside the transport.
- An absent `automation` key in a successful reply means none found, because Home Assistant omits empty sets.
- Use a separate short session. Existing tests pin the exact commands sent in the discovery and inventory sessions.
- If one entity fails, it stays unknown and the others continue. A lost connection stops the loop and keeps earlier answers.

Tests (`tests/test_discovery.py`)

- `test_related_sends_only_auth_and_search_related`
- `test_related_keeps_only_automation_ids`
- `test_related_empty_result_is_checked`
- `test_related_error_leaves_entity_unknown` (also covers an unknown command)
- `test_related_timeout_keeps_earlier_answers`
- `test_related_malformed_payload_is_unknown`
- `test_related_without_credentials_does_not_connect`
- `test_related_failure_redacts_the_token`
- `test_command_params_cannot_replace_the_type`

**Done when** the reader never raises to its caller and the existing discovery tests pass unedited.

### 6. [x] Event store

Files: `events/__init__.py`, `events/models.py`, `events/store.py` (all new)

```python
EventType = Literal["proposal_created"]  # PR 3 adds the others with their callers

class ProposalEvent(BaseModel):  # frozen, extra="forbid"
    seq: int            # global, 1..n
    proposal_id: str
    version: int        # per proposal, 1..n
    type: EventType
    payload_hash: str
    created_at: str     # UTC, ISO 8601
    prev_hash: str
    hash: str           # SHA-256 over every other field

class EventStoreError(RuntimeError): ...

class VersionConflictError(EventStoreError):
    expected: int
    actual: int

class EventStore:
    def __init__(self, path: Path) -> None: ...
    def append(
        self, *, proposal_id: str, type: EventType, payload_hash: str, expected_version: int
    ) -> ProposalEvent: ...
    def record_created(self, items: Iterable[tuple[str, str]]) -> int: ...  # rows added
    def verify_chain(self) -> int | None: ...  # first broken seq, None if intact
```

- `expected_version` is per proposal, and `0` means no events yet. The hash chain is global.
- Each write opens `BEGIN IMMEDIATE` first, then reads the version and the last hash, then inserts. With a plain `BEGIN`, losing threads get "database is locked" instead of a version conflict.
- `record_created` checks and inserts all items in one transaction and skips pairs already recorded.
- Set WAL once in the constructor. Use one connection per operation, `isolation_level=None` and `timeout=5`.
- Schema: `seq INTEGER PRIMARY KEY`, `UNIQUE(proposal_id, version)`, a unique partial index on `(proposal_id, payload_hash) WHERE type = 'proposal_created'`, triggers that abort `UPDATE`, `DELETE` and an `INSERT` that would replace a row (a file missing any of them or the index is refused), and `PRAGMA user_version = 1`.
- `verify_chain` also checks that `seq` and each proposal's versions have no gaps.
- Wrap `sqlite3.Error` in `EventStoreError`. Never delete, rename or recreate a bad file.
- Rows hold ids, hashes and times only, because aliases contain device names.

Tests (`tests/test_events.py`)

- `test_store_uses_wal`
- `test_stale_expected_version_is_rejected`
- `test_concurrent_appends_with_same_expected_version_have_one_winner`: barrier, 8 threads, distinct hashes, repeated rounds. Every loser gets `VersionConflictError`.
- `test_concurrent_record_created_appends_once`
- `test_versions_are_per_proposal_and_chain_is_global`
- `test_payload_a_b_a_appends_two_events`
- `test_update_and_delete_are_refused`
- `test_verify_chain_finds_an_edited_and_a_missing_row`
- `test_corrupt_file_is_left_untouched`
- `test_newer_schema_is_refused`

**Done when** the tests pass and `events/` imports nothing else from `energy_advisor`.

### 7. [x] Options and CLI

Files: `home_energy_agent/config.yaml`, `home_energy_agent/translations/{en,es}.yaml`, `addon.py`, `cli.py`, `web/app.py`

```python
RelatedReader = Callable[[Sequence[str]], Mapping[str, tuple[str, ...]]]

# New ServeSettings fields
allow_automation_apply: bool = False
events_db: Path | None = None
related_factory: RelatedReader | None = None  # tests
```

- Add-on option `allow_automation_apply: false`, schema `bool`. Its description says this version applies nothing even when it is on.
- `serve` gains `--allow-automation-apply` and `--events-db PATH`. There is no default path and no environment variable.
- `serve_argv` passes `--events-db /data/events.db`, except in demo mode, so demo proposals never enter the log.
- `_validate_settings` rejects demo combined with an events DB.

Tests (`tests/test_addon.py`, `tests/test_cli.py`)

- `test_apply_flag_is_off_by_default_and_when_missing`
- `test_apply_flag_reaches_serve_argv`
- `test_invalid_apply_flag_is_rejected`
- `test_live_addon_passes_events_db_and_demo_does_not`
- `test_serve_rejects_demo_with_events_db`
- `test_option_is_translated_in_both_languages`

**Done when** an existing `options.json` without the new key behaves as `false`.

### 8. [x] Wire into `/api/analyze`

File: `web/app.py`

Added to each proposal:

```json
"policy": {
  "outcome": "proposal_only",
  "reasons": [{"code": "automation_apply_disabled", "subject": ""}]
},
"constraints": {
  "verdict": "allowed",
  "results": [
    {"check": "entity_available", "status": "pass", "code": "ok",
     "entity_id": "climate.living_room", "related": [], "related_total": 0}
  ]
}
```

Added at the top level (`status` is `ok`, `disabled`, `unavailable` or `chain_broken`):

```json
"events": {"status": "ok", "appended": 0}
```

- Order: build proposals, read related automations, evaluate, record events, save the snapshot. Blocking calls run in a worker thread.
- Read related automations for action targets only. With no automation proposals, open no socket.
- Reader by mode: `related_factory` if set; `demo_related_automations` in demo; nothing (all unknown) with an injected `inventory_factory`; otherwise `read_related_automations_from_env`.
- Wait at most 4 seconds for that read, then continue with `unknown`.
- `policy.outcome` and `constraints.verdict` stay independent. A proposal can be applied in PR 3 only if the outcome is `approval_required`, the verdict is `allowed` and the event status is `ok` (risk 7).
- A `blocked` proposal is still returned and still recorded, so the reason is visible.
- If evaluation raises, keep the proposal with `outcome: "blocked"`, reason `evaluation_failed`, and `constraints: null`.
- Open the store and run `verify_chain` once in `create_app`. A broken chain gets no more rows. No path gives `disabled`; an unusable file gives `unavailable`. Log the exception type only.
- Attach the results in `_proposal_payload`. `Proposal` forbids extra fields.
- Keep the module-level name `build_proposals`, which a test patches.
- Nothing new may reach `AdvisorDeps`, the harness or Ask.

Tests (`tests/test_web.py`; event tests use `_config_settings`)

- `test_every_proposal_has_policy_and_constraints`
- `test_apply_flag_changes_only_the_policy_outcome`
- `test_failed_constraint_gives_a_blocked_verdict_even_with_the_apply_flag_on`
- `test_repeated_analysis_appends_nothing`
- `test_language_change_appends_nothing`
- `test_event_log_holds_no_names`
- `test_unusable_event_db_keeps_the_report`
- `test_broken_chain_is_reported_and_not_extended`
- `test_evaluation_failure_blocks_the_proposal_and_keeps_the_report`
- `test_demo_opens_no_socket_and_no_db`
- `test_injected_inventory_never_reads_related`
- `test_slow_related_read_is_unknown`
- `test_no_automation_proposals_means_no_related_read`
- `test_new_fields_never_reach_the_model`
- `test_analysis_sends_no_home_assistant_writes`: only GET requests and commands in `_READ_ONLY_COMMANDS`.

**Done when** there are no new routes and `git diff main -- src/energy_advisor/web/index.html` is empty.

### 9. [x] Record the write-access findings (no code)

Update section 5 of `plan.md` with what the source shows. This was read from Core 2026.12.3 and Supervisor `main` on 2026-12-27, not tested on a live instance.

- `GET`, `POST` and `DELETE` on `/api/config/automation/config/<id>` all require an admin user. The Supervisor's Home Assistant user is an admin, so add-on writes should work today.
- Supervisor `main` is preparing to call Core as each add-on instead of as itself. That could remove admin access later.
- `POST` already reloads the automation, so no separate `automation/reload` call is needed.
- `POST` rewrites the whole `automations.yaml`. It also adds ids to entries that lack one, and probably drops comments.
- Assumption 2 in the plan looks wrong: the endpoint does not check that `automations.yaml` is included, so a YAML-only home could get "ok" with nothing loaded. PR 3 must confirm that the automation entity appears.

Optional check on a real instance: `GET /api/config/automation/config/xalet_energy_probe` should return 404 with admin access and 401 without. Never use a real id, because the reply is a full automation config.

**Done when** section 5 separates what was read from what PR 3 must test live.

### 10. [x] Docs, release and gates

- `DOCS.md`: read-only guarantee (add `search/related`), options table, the sentence saying conflicts are not checked, and a note on `/data/events.db`. Say that results are in the JSON and not yet on the cards.
- `README.md`: the two lists of Home Assistant reads. Also update the docstrings in `inventory/transport.py` and `web/app.py`.
- `plan.md`: the changes listed under Scope.
- `CHANGELOG.md`, version `0.5.0` in `home_energy_agent/config.yaml`, and the version pinned in `tests/test_addon.py`.

```bash
ruff check .
pytest
PYDANTIC_AI_NO_BANNER=1 PYDANTIC_AI_NO_VERSION_CHECK=1 inspect eval evals/energy_advisor_eval.py --model mockllm/model --display plain --log-dir logs
```

**Done when** all three gates pass and every `reviewer` finding is fixed.

## Risks

1. **`none_found` does not prove there is no conflict.** An entity search misses automations that target the entity through a device, area, label, group or script, and schedules stored in the thermostat.
2. **A related automation may only read the entity**, for example as a trigger. A user's own pasted copy of a proposal also shows up as related.
3. **`search/related` is confirmed from source only.** It needs no admin access and the Supervisor proxy does not block it. If it fails on a real instance, conflicts read `unknown` and nothing else breaks.
4. **Payloads can return to an earlier value.** A scan after 23:00 sees the lowered setpoint, so A, B, A is normal and the last event may not match the current payload. PR 3 must compare digests with the live proposal, not rely on `expected_version` alone.
5. **The hash chain has no key.** It finds accidental edits, not someone who rewrites the whole file or removes the last rows. Do not call it tamper-proof.
6. **Protection matches entity ids, not names.** `switch.relay_2` named "Fridge" is not protected.
7. **PR 2 tests the race in the store, not a real approval.** PR 3 needs its own concurrent approve test, and must refuse to apply on any verdict but `allowed`, or when the event status is not `ok`.
