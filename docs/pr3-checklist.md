# PR 3 checklist: action gateway, approve and rollback

Implements the PR 3 row of [`plan.md`](plan.md). Branch: `feat/action-gateway-pr3`.

## Scope

**In:** `gateway/`, gated Home Assistant writes, approve, reject, disable and remove routes, an audit history route, UI controls, the `protected_entities` option.

**Out:** editing an applied automation, re-enabling (done in Home Assistant), new templates, Ask integration, event schema migration, live tests.

## Decisions

- Disable calls `automation.turn_off` on the entity resolved from an `xalet_energy_` config id. It is the one write besides config `POST` and `DELETE`.
- The event log stays at schema version 1: `type` is unconstrained text, and a new column would break existing hashes.
- Only approve needs `allow_automation_apply`. Disable and remove work with it off.
- Apply writes the last automation first; disable and remove go first to last. In both templates the last one is the safe half (restore, stop).
- An interrupted apply is never resumed or cleaned up on its own. The card offers Remove only.

## Lifecycle

The state comes from the last event that is not `proposal_created`.

| Last event | State | Allowed |
|---|---|---|
| none | `pending` | approve, reject |
| `proposal_rejected` | `rejected` while its hash equals the current `payload_hash`, else `pending` | approve (and reject when `pending`) |
| `proposal_approved` | `applying` while in flight in this process, else `interrupted` | none, or remove when interrupted |
| `automation_applied` | `applied` | disable, remove |
| `automation_disabled` | `disabled` | remove |
| `automation_apply_failed` (cleanup confirmed) | `failed` | approve, reject |
| `automation_rollback_failed` (something may remain) | `cleanup_needed` | remove |
| `automation_removed` | `removed` | approve, reject |

The table is what a card offers. The gateway also accepts remove in every state except while this process is applying, so an orphan (lost log, late `POST`) can always be removed. The routes offer Remove when approve returns `automation_exists`.

A broken hash chain blocks approve and reject, not disable or remove. Those proceed if the proposal's events can be read. If they cannot, remove still deletes and reports `outcome_not_logged`.

## Checklist

One commit per item.

### 1. [x] `protected_entities` option

Files: `policy/schema.py`, `addon.py`, `cli.py`, `web/app.py`, `home_energy_agent/config.yaml`, `translations/{en,es}.yaml`

```python
def load_default_policy(
    *, allow_automation_apply: bool = False, extra_protected: Sequence[str] = ()
) -> Policy: ...
# ServeSettings: protected_entities: tuple[str, ...] = ()
```

- Option default `[]`, schema `- str`. A missing key means `[]`; a non-list is an error.
- The final list is the defaults plus the user globs, without repeats. User globs never remove a default. Reuse `EntityPattern`.
- Pass each as `--protected-entity=GLOB` (one token, so a value cannot become a flag).
- Blank, uppercase, dotless or `[...]` globs stop startup.

Tests: `test_user_globs_are_added_to_defaults`, `test_user_globs_cannot_remove_a_default`, `test_invalid_glob_stops_startup`, `test_missing_option_means_no_extra_globs`, `test_protected_entities_reach_serve_argv`

**Done when** a user glob blocks a proposal and every default still blocks.

### 2. [x] Planned writes and digest

Files: `gateway/__init__.py`, `gateway/digest.py`

```python
MAX_AUTOMATIONS = 2  # may grow later, never shrink

class AutomationWrite(NamedTuple):
    config_id: str
    config: dict[str, object]

def config_ids(proposal_id: str) -> tuple[str, ...]: ...  # every slot
def planned_writes(proposal: AutomationProposal) -> tuple[AutomationWrite, ...]: ...
def approval_digest(writes: Sequence[AutomationWrite]) -> str: ...
```

- Id: `xalet_energy_<first 16 hex of sha256(proposal_id)>_<slot>`, slots from 1.
- The SHA-256 covers config ids and the full `to_ha_dict()` output, alias and description included. The executor sends those same objects.
- `planned_writes` raises above `MAX_AUTOMATIONS`.
- The digest has no key. Docs must not call it a cryptographic signature.

Tests: `test_digest_changes_with_alias_description_and_setpoint`, `test_digest_differs_from_payload_hash`, `test_config_ids_are_stable_safe_and_distinct`, `test_displayed_yaml_equals_planned_configs`, `test_too_many_automations_is_refused`

**Done when** the YAML on the card parses to exactly the configs that would be sent.

### 3. [x] Event types and reads

Files: `events/models.py`, `events/store.py`

```python
EventType = Literal[
    "proposal_created", "proposal_approved", "proposal_rejected",
    "automation_applied", "automation_apply_failed", "automation_rollback_failed",
    "automation_disabled", "automation_removed",
]
def events(self, proposal_id: str | None = None) -> tuple[ProposalEvent, ...]: ...
```

- `payload_hash` column: the content hash for `proposal_created` and `proposal_rejected`, the approval digest for the rest. Say so in the docstring.
- `events()` wraps validation errors in `EventStoreError`.
- Keep `events_created_once`. `UNIQUE(proposal_id, version)` plus `append` already gives one winner.

Tests: `test_new_types_need_no_schema_change`, `test_existing_v1_log_accepts_new_events`, `test_events_are_filtered_and_ordered`, `test_unknown_stored_type_is_a_store_error`, `test_concurrent_approvals_have_one_winner`

**Done when** a 0.5.0 log opens, extends and verifies.

### 4. [x] Home Assistant writer

File: `ha_client.py`

```python
class HomeAssistantWriteError(HomeAssistantError):
    status: int | None  # None: timeout or lost connection, outcome unknown

class AutomationState(NamedTuple):
    entity_id: str
    enabled: bool

class AutomationWriter:
    @classmethod
    def from_env(cls, transport: httpx.BaseTransport | None = None, timeout: float = 15.0) -> Self: ...
    def close(self) -> None: ...
    def read_config(self, config_id: str) -> dict[str, Any] | None: ...  # None on 404
    def write_config(self, config_id: str, config: Mapping[str, object]) -> None: ...
    def delete_config(self, config_id: str) -> None: ...
    def find_automation(self, config_id: str) -> AutomationState | None: ...
    def turn_off(self, config_id: str) -> None: ...
```

- A separate class: `HomeAssistantClient` is the `data_source` inside `AdvisorDeps`, so it gets no write methods.
- Every method requires `^xalet_energy_[0-9a-f]{16}_[1-9]$` before any request.
- `find_automation` reads `GET /api/states` and matches an `automation.*` item on `attributes.id`. State must be `on` or `off`; two matches is an error. Discard everything else.
- No redirects and no write retries. Errors carry the status only, never Home Assistant's body or the token.

Tests: `test_writer_refuses_foreign_ids`, `test_write_status_mapping` (200, 401, 403, 404, 500), `test_timeout_has_unknown_outcome`, `test_find_automation_matches_attribute_id_not_alias`, `test_unavailable_automation_is_not_found`, `test_turn_off_targets_only_the_resolved_entity`, `test_read_client_has_no_write_methods`, `test_write_errors_hide_body_and_token`

**Done when** all of it passes on `MockTransport`.

### 5. [x] Executor: approve and apply

File: `gateway/executor.py`

```python
class GatewayRefused(RuntimeError):
    code: str

class GatewayResult(BaseModel):  # frozen, extra="forbid"
    state: ProposalState
    version: int
    code: str
    enabled: bool | None = None

def proposal_state(
    events: Sequence[ProposalEvent], *, payload_hash: str | None, in_flight: bool
) -> ProposalState: ...

class ActionGateway:
    def __init__(self, store: EventStore, policy: Policy, *,
                 writer_factory: Callable[[], AutomationWriter] = AutomationWriter.from_env,
                 confirm_timeout: float = 5.0) -> None: ...
    def approve(self, proposal: AutomationProposal, *, digest: str, expected_version: int,
                inventory: HomeInventory | None,
                related: Mapping[str, tuple[str, ...]]) -> GatewayResult: ...
```

Under one process-wide lock, in this order:

1. `verify_chain()` is `None`, the state allows approve, the version matches.
2. `evaluate()` is `approval_required`, the `run_constraints()` verdict is exactly `allowed` (`unverified` blocks), the recomputed digest matches.
3. Preflight: `read_config` is `None` for every slot. Then `delete_config` on one absent slot must answer 400 or 404. Anything else means rollback may not work, so refuse before creating anything.
4. Append `proposal_approved`. This is the claim: a `VersionConflictError` means no write.
5. `POST` in reverse order. After each, poll `find_automation` until `confirm_timeout`.
6. Append `automation_applied`.

- On any failure after step 4, clean up (best effort): `DELETE` the slots first to last, confirming each, and stop at the first that is not confirmed absent, so the safe half never goes while a risky one may remain.
- A slot is confirmed absent only when `read_config` and `find_automation` both return `None` within `confirm_timeout`. Any error means not confirmed. A failed `DELETE` is tolerated only with status 400 or 404.
- Only a `POST` answered with 400, 401, 403, 404, 405 or 500 definitely failed. Any other failure (another status, timeout, lost connection, unexpected exception) may still land. It always logs `automation_rollback_failed`, and its slot counts as absent only if the `DELETE` removed something.
- Otherwise append `automation_apply_failed` when every slot is confirmed absent, else `automation_rollback_failed`.
- `/api/analyze` can append `proposal_created` during an apply and take the version. Re-read and retry the outcome append when only such rows intervened.
- If the outcome cannot be logged, return an error. The state reads `interrupted`.
- If an automation loads `off` while others are still to be written, stop and clean up, code `loaded_disabled`. If the last one written is `off`, return `enabled=False`.

Tests: `test_approve_applies_exact_digested_configs`, `test_each_gate_blocks_before_any_write` (flag, policy, `blocked`, `unverified`, digest, version, chain), `test_apply_order_is_last_first`, `test_concurrent_approve_applies_once`, `test_second_failure_deletes_first_and_is_logged`, `test_timed_out_post_is_also_deleted`, `test_failed_rollback_needs_cleanup`, `test_not_loaded_automation_rolls_back` (non-UI `automations.yaml`), `test_undeletable_home_is_refused_before_post`, `test_existing_config_is_not_overwritten`, `test_analyze_during_apply_does_not_lose_the_outcome`, `test_crash_after_claim_is_interrupted`, `test_only_executor_calls_write_methods` (AST scan)

**Done when** no test path leaves an automation in Home Assistant without an event that permits Remove.

### 6. [x] Executor: reject, disable, remove

File: `gateway/executor.py`

```python
def reject(self, proposal: AutomationProposal, *, expected_version: int) -> GatewayResult: ...
def disable(self, proposal_id: str, *, expected_version: int) -> GatewayResult: ...
def remove(self, proposal_id: str, *, expected_version: int) -> GatewayResult: ...
```

- Disable and remove need only the logged proposal id, never the in-memory proposal.
- Write to Home Assistant, confirm, then log. Remove is idempotent, so a crash before logging is fixed by clicking again.
- Disable confirms every found automation reads `off`. If none is loaded and no config is stored, say so and offer Remove. A stored config that is not loaded fails the disable.
- A Home Assistant failure appends nothing and leaves the state unchanged.
- Remove deletes first to last, confirms each slot as in item 5, and stops at the first one that is not confirmed absent.

Tests: `test_reject_writes_nothing_to_ha`, `test_disable_and_remove_work_without_a_snapshot`, `test_remove_after_manual_delete_succeeds`, `test_remove_cleans_an_interrupted_apply`, `test_partial_disable_is_not_logged_as_disabled`, `test_rollback_works_with_apply_flag_off`, `test_reapprove_after_remove`

**Done when** every state in the lifecycle table has a tested way out.

### 7. [x] Restrict who can call the proposal routes

Files: `web/app.py`, `cli.py`, `addon.py`

```python
# ServeSettings
write_clients: frozenset[str] = frozenset({"127.0.0.1", "::1"})
```

- The add-on passes `--write-client=172.30.32.2`, the Supervisor ingress address.
- Guard every `/api/proposals*` route on the socket peer. Any client can send `X-Ingress-Path`, so it proves nothing.
- Set `proxy_headers=False` in `run_server`, so `X-Forwarded-For` cannot change the peer.
- For a loopback peer, also require a loopback `Host`, against DNS rebinding.
- `/api/health` stays open for the watchdog.

Tests: `test_other_container_cannot_reach_proposal_routes`, `test_forged_forwarded_and_ingress_headers_are_ignored`, `test_loopback_requires_loopback_host`, `test_health_stays_open`, `test_addon_trusts_only_the_supervisor`

**Done when** a peer outside `write_clients` gets 403 on every proposal route.

### 8. [x] Approval data in `/api/analyze`

File: `web/app.py`

```json
"approval": {"digest": "…", "version": 1, "state": "pending", "actions": ["approve", "reject"]}
```

- `null` for manual proposals, in demo mode, or when the log is not `ok`.
- The server computes `actions`. It omits `approve` unless policy is `approval_required` and the verdict is `allowed`.
- Keep the typed `AutomationProposal`s in `AnalysisSnapshot`. Read the version after `_record_created`.
- Nothing new reaches `AdvisorDeps`, the harness or Ask.

Tests: `test_approval_fields_follow_policy_verdict_and_state`, `test_manual_and_demo_have_no_approval`; extend `test_new_fields_never_reach_the_model` and `test_analysis_sends_no_home_assistant_writes`

**Done when** analysis with the flag on still sends only GETs and read-only commands.

### 9. [x] Action routes

File: `web/app.py`

```python
class ApproveRequest(BaseModel):  # extra="forbid"
    digest: str
    expected_version: int

class VersionRequest(BaseModel):  # reject, disable, remove
    expected_version: int

def fresh_inventory_scanner(settings: ServeSettings) -> InventoryFactory: ...
# POST /api/proposals/{proposal_id}/{approve,reject,disable,remove}
```

- All four routes require `POST` with a JSON content type and reject demo mode. Approve also requires `allow_automation_apply`.
- Approve and reject look the proposal up in the current snapshot. If it is missing (restart, new analysis), answer 409 "run the analysis again". The client never sends a spec.
- Approve re-scans. `inventory_scanner` returns the earlier scan under `auto_discover`, the add-on default, so use `scan_home_inventory_from_env` there.
- Run gateway calls in a worker thread.
- Status codes: 403 demo, flag or peer; 404 unknown id; 409 stale or blocked, with a `code`; 415 not JSON; 422 bad body; 502 Home Assistant failure, with `copy_yaml: true` for approve; 503 log unusable.

Tests: `test_routes_require_json_post`, `test_demo_rejects_all_actions`, `test_approve_requires_the_flag`, `test_approve_rescans_in_auto_discover_mode`, `test_approve_blocks_when_device_became_unavailable`, `test_unverified_related_read_blocks`, `test_language_change_makes_digest_stale`, `test_restart_requires_new_analysis_but_allows_remove`, `test_encoded_proposal_id_routes`, `test_concurrent_approve_requests_apply_once`, `test_ha_failure_offers_copy_yaml`

**Done when** two simultaneous approve requests give one 200, one 409 and one set of POSTs.

### 10. [x] Audit history route

File: `web/app.py`

`GET /api/proposals/history` returns `{"status", "managed": [...], "events": [...]}`.

- `managed`: every proposal in `applied`, `disabled`, `interrupted` or `cleanup_needed`, with state, version, actions and `hash` (the first 12 characters of the approval digest), computed over the whole log.
- `events`: the newest 100, with time, type, proposal id and short hash.

Tests: `test_history_lists_managed_after_restart`, `test_managed_is_not_cut_by_the_event_limit`, `test_history_has_no_names_or_yaml`, `test_history_reports_unusable_log`

**Done when** an applied automation whose card has disappeared can still be removed.

### 11. [x] UI

Files: `web/index.html`, `engine/proposal_text.py`, `tests/test_web.py`

- Buttons come from `actions`. Show policy and constraint reasons on the card, with related automations as a warning.
- Approve asks for confirmation and says that Home Assistant rewrites `automations.yaml`, which may drop comments. Show both setpoints.
- Disable all buttons while a request runs. On 409, ask for a new analysis.
- "Copy YAML" always works, and is highlighted on a 502.
- A "Managed by Xalet Energy" list (Disable, Remove) and an "Audit history" section, both loaded at page start.
- After disable or remove, warn that a lowered setpoint or a running charger is not restored.
- Show a note when an applied digest differs from the current proposal.
- `encodeURIComponent` for ids, relative URLs, text nodes only, strings in both languages.
- Reword both `step_paste` texts and `proposalsHelp`, which say nothing is written. Warn against both approving and pasting.
- Replace `test_proposals_have_no_route_and_no_approval_controls` but keep its `innerHTML` check.

Tests: `test_card_buttons_follow_actions`, `test_managed_list_renders_without_a_snapshot`, `test_new_ui_strings_exist_in_both_languages`, `test_ui_still_uses_no_inner_html`

**Done when** the UI tests cover each state.

### 12. [x] Docs, release and gates

- `docs/plan.md`: add the two failure events to the event store row; point "To test live before PR 3" at the manual section below.
- `DOCS.md`: replace the read-only guarantee with the exact write list; document options, states, event types, rollback limits, that any Home Assistant user who can open the panel may approve, and that new protected globs do not touch applied automations.
- Update the READMEs, add-on description, option translations, CLI help and module docstrings that still say "read-only" or "applies nothing".
- `CHANGELOG.md`: warn that anyone who already set `allow_automation_apply: true` gets a live Approve button on upgrade.
- Version `0.6.0` everywhere the version is pinned.
- Run `ruff check .`, `pytest`, the mock eval and the `reviewer` subagent.

**Done when** all gates pass and every reviewer finding is fixed.

## Manual live-HA verification

Not part of the offline loop, and not done by it. These are assumptions until someone runs them on a real instance.

1. `POST`, `GET` and `DELETE` through the Supervisor proxy, especially `DELETE`.
2. The status for deleting an unknown id (the preflight expects 400 or 404).
3. `attributes.id` appears on the automation's state, and how soon after `POST`.
4. With a non-UI `automations.yaml`, approve fails cleanly and offers Copy YAML.
5. Disable survives a restart. After remove and re-approve, the automation starts `on`.
6. The ingress peer is `172.30.32.2`, and encoded proposal ids survive ingress.
7. What happens to comments in `automations.yaml`.
8. The Ingress iframe allows the approve confirmation dialog (`window.confirm`). If it does not, Approve does nothing.
