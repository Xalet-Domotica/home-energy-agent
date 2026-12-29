"""FastAPI application for the local, Ingress-ready energy advisor UI.

An analysis is read-only towards Home Assistant: it checks the proposals against the
policy and the constraints and applies nothing. Only the ``POST`` routes under
``/api/proposals`` change anything, through the action gateway.
Outside demo mode, proposed automations are also looked up with ``search/related``.
Before the analysis, the climate entities are listed on their own and their history of
the last complete days is read for the heating findings.
Proposals are logged locally at ``ServeSettings.events_db``, when it is set. Secrets
stay in the environment and are stripped from every HTTP error. The latest analysis
snapshot stays in memory so a follow-up question does not fetch seven days of history
again.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import threading
import time
import traceback
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

import httpx
import httpx2
import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.exceptions import AgentRunError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from energy_advisor import __version__
from energy_advisor.agent.advisor import run_analysis
from energy_advisor.agent.deps import (
    AdvisorDeps,
    decimal_from_engine,
    optional_decimal,
    resolve_timezone,
)
from energy_advisor.agent.harness import AskStage
from energy_advisor.agent.models import EnergyReport
from energy_advisor.agent.qa import run_followup
from energy_advisor.config import AdvisorConfig, apply_entity_overrides, load_config
from energy_advisor.constraints.engine import run_constraints
from energy_advisor.demo_data import (
    DEMO_END,
    DemoDataSource,
    demo_advisor_config,
    demo_home_inventory,
    demo_related_automations,
)
from energy_advisor.engine.detectors import Finding
from energy_advisor.engine.gas import is_cubic_metres, total_gas_m3
from energy_advisor.engine.metrics import EnergySummary, calculate_energy_summary
from energy_advisor.engine.proposal_text import text as proposal_text
from energy_advisor.engine.proposals import (
    AutomationProposal,
    Proposal,
    build_proposals,
    payload_hash,
    render_yaml,
)
from energy_advisor.engine.thermal import (
    climate_window,
    detect_thermal_findings,
    setpoint_limits,
)
from energy_advisor.events import EventStore, EventStoreError, ProposalEvent
from energy_advisor.formatters import decimal_json
from energy_advisor.gateway.digest import approval_digest, planned_writes
from energy_advisor.gateway.executor import (
    ActionGateway,
    GatewayRefused,
    GatewayResult,
    allowed_actions,
    proposal_state,
)
from energy_advisor.ha_client import (
    ClimateHistorySource,
    EnergyDataSource,
    HomeAssistantClient,
    HomeAssistantError,
    MeterHistorySource,
)
from energy_advisor.ha_env import SECRET_ENV_VARS
from energy_advisor.ha_env import redact_secrets as redact_env_secrets
from energy_advisor.inventory.discovery import (
    discover_from_env,
    notes_after_entity_overrides,
    read_related_automations_from_env,
    scan_climate_inventory_from_env,
    scan_home_inventory_from_env,
)
from energy_advisor.inventory.models import DiscoveryError, HomeInventory
from energy_advisor.policy import (
    Policy,
    PolicyDecision,
    PolicyReason,
    evaluate,
    load_default_policy,
)
from energy_advisor.web.llm_setup import (
    LlmSetupError,
    RuntimeLlm,
    apply_runtime_config,
    discover_ollama_models,
    error_payload,
    llm_ready,
    llm_status,
    runtime_from_startup,
    scrub_payload,
    test_cloud_connection,
)

SourceMode = Literal["demo", "live", "auto-discover"]
Language = Literal["en", "es"]
# ``scanned``: the home was read, even if nothing relevant was found.
# ``unavailable``: it was not, so there are no inventory-based proposals.
InventoryStatus = Literal["scanned", "unavailable"]
# Only ``ok`` means the event log was written, or had nothing new to write.
EventStatus = Literal["ok", "disabled", "unavailable", "chain_broken"]

# How long a finished analysis still waits for the home scan.
SCAN_GRACE_SECONDS = 10.0
# How long an analysis waits for the list of climate entities.
CLIMATE_LIST_WAIT_SECONDS = 10.0
# How long an analysis waits for the related-automation read.
RELATED_WAIT_SECONDS = 4.0

# Gateway codes that are not a stale or blocked request (409).
_LOG_CODES = frozenset({"log_broken", "log_unavailable"})
_HA_FAILURE_CODES = frozenset(
    {"ha_unavailable", "rollback_unavailable", "disable_failed", "remove_failed"}
)
_FAILED_APPLY_CODES = frozenset({"apply_failed", "rollback_failed", "loaded_disabled"})
# The history lists these as managed: something may be in Home Assistant.
_MANAGED_STATES = frozenset({"applied", "disabled", "interrupted", "cleanup_needed"})
_HISTORY_EVENTS = 100
_SHORT_HASH_CHARS = 12
_REFUSAL_MESSAGES: dict[str, str] = {
    "analysis_required": "run the analysis again",
    "apply_disabled": "applying automations is turned off",
    "demo_mode": "demo mode changes nothing",
    "invalid_request": "invalid request",
    "json_required": "the content type must be application/json",
    "unknown_proposal": "unknown proposal",
}

_SECRET_ENV_VARS = SECRET_ENV_VARS
_INDEX_PATH = Path(__file__).with_name("index.html")
_MAX_QUESTION_CHARS = 4000
_INGRESS_PATH = re.compile(r"^/[A-Za-z0-9._~/-]*$")
# Searched anywhere in the path: the router strips ``root_path``, which any client
# can choose with ``X-Ingress-Path``, so a prefix check could be walked around.
_PROPOSAL_PATH = re.compile(r"/api/proposals(?:/|$)")
# ``Host`` as ``name``, ``name:port`` or ``[v6]:port``.
_HOST_HEADER = re.compile(r"^(?:\[(?P<v6>[^\]]*)\]|(?P<name>[^:\[\]]*))(?::\d*)?$")
DEFAULT_WRITE_CLIENTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})
_ASK_STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}
_ASK_STAGE_LABELS: dict[Language, dict[AskStage, str]] = {
    "en": {
        "preparing_snapshot": "Loading 7-day snapshot & hourly breakdown…",
        "querying_model": "Thinking with {model}…",
        "verifying_answer": "Checking numbers & polarity…",
    },
    "es": {
        "preparing_snapshot": "Cargando la instantánea de 7 días y el desglose horario…",
        "querying_model": "Pensando con {model}…",
        "verifying_answer": "Comprobando cifras y polaridad…",
    },
}
_LOGGER = logging.getLogger(__name__)
_RUNTIME_ERRORS = (
    HomeAssistantError,
    DiscoveryError,
    AgentRunError,
    httpx.HTTPError,
    httpx2.HTTPError,
    ValueError,
    LlmSetupError,
    ValidationError,
    yaml.YAMLError,
    OSError,
)

SourceFactory = Callable[[], EnergyDataSource]
InventoryFactory = Callable[[], HomeInventory | None]
_Body = TypeVar("_Body", bound=BaseModel)
RelatedReader = Callable[[Sequence[str]], Mapping[str, tuple[str, ...]]]


class AnalyzeRequest(BaseModel):
    """Optional overrides for one analysis run."""

    model_config = ConfigDict(extra="forbid")

    no_llm: bool | None = None
    language: Language | None = None
    model: str | None = None


class AskRequest(BaseModel):
    """One follow-up question about the cached analysis."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=_MAX_QUESTION_CHARS)
    language: Language | None = None
    model: str | None = None


class ApproveRequest(BaseModel):
    """Approve the automations that ``digest`` describes."""

    model_config = ConfigDict(extra="forbid", strict=True)

    digest: str
    expected_version: int


class VersionRequest(BaseModel):
    """Reject, disable or remove the proposal at the version the caller read."""

    model_config = ConfigDict(extra="forbid", strict=True)

    expected_version: int


class OllamaDiscoverRequest(BaseModel):
    """Probe an Ollama host and list installed models."""

    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None


class CloudTestRequest(BaseModel):
    """Check OpenAI or Anthropic connectivity without echoing the key."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai", "anthropic"]
    api_key: str | None = None
    model: str | None = None


class LlmApplyRequest(BaseModel):
    """Apply a provider and model to the current UI session."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["none", "ollama", "openai", "anthropic"]
    model: str | None = None
    ollama_base_url: str | None = None
    api_key: str | None = None


@dataclass
class ServeSettings:
    """Runtime defaults for ``energy-advisor serve``."""

    demo: bool = False
    auto_discover: bool = False
    config_path: Path | None = None
    no_llm: bool = False
    model: str | None = None
    language: Language = "en"
    timezone: str | None = None
    timeout: float | None = None
    days: int = 7
    ev_charger_entity: str | None = None
    battery_soc_entity: str | None = None
    source_factory: SourceFactory | None = None
    inventory_factory: InventoryFactory | None = None
    climate_factory: InventoryFactory | None = None  # tests
    allow_automation_apply: bool = False
    events_db: Path | None = None
    related_factory: RelatedReader | None = None  # tests
    protected_entities: tuple[str, ...] = ()  # added to the packaged globs
    # Socket peers that may call the /api/proposals routes.
    write_clients: frozenset[str] = DEFAULT_WRITE_CLIENTS


class RuntimeConfig(NamedTuple):
    """Config for one analysis run and the diagnostics that go with it."""

    config: AdvisorConfig
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    # Set by auto-discovery only, which scans the home while it discovers.
    inventory: HomeInventory | None = None


@dataclass
class AnalysisSnapshot:
    """In-memory result of the latest analysis. Contains no secrets."""

    source: SourceMode
    language: Language
    no_llm: bool
    model: str | None
    deps: AdvisorDeps
    summary: EnergySummary
    report: EnergyReport | None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    # For the payload only. Neither may reach AdvisorDeps, the harness or Ask.
    inventory: HomeInventory | None = None
    proposals: tuple[dict[str, Any], ...] = ()
    events_status: EventStatus = "disabled"
    events_appended: int = 0
    # By proposal id, as analysed. Approve and reject act on these, never on client input.
    automations: Mapping[str, AutomationProposal] = field(default_factory=dict)


@dataclass
class SessionState:
    """Process-wide cache for one server. Guarded by ``lock``."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    snapshot: AnalysisSnapshot | None = None
    runtime: RuntimeLlm = field(
        default_factory=lambda: runtime_from_startup(no_llm=True, model=None)
    )


class IngressPathMiddleware:
    """Copy ``X-Ingress-Path`` onto the ASGI ``root_path``."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {
                key.decode("latin-1").lower(): value.decode("latin-1")
                for key, value in scope.get("headers", [])
            }
            ingress = safe_ingress_path(headers.get("x-ingress-path"))
            if ingress:
                scope["root_path"] = ingress
        await self.app(scope, receive, send)


class ProposalGuardMiddleware:
    """Let only the allowed socket peers reach ``/api/proposals``.

    Forwarding and ingress headers are ignored, because any client can send them.
    A loopback peer must also name a loopback ``Host``, against DNS rebinding.
    """

    def __init__(self, app: ASGIApp, write_clients: frozenset[str]) -> None:
        self.app = app
        self.allowed = frozenset(_peer_address(client) for client in write_clients)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or not _PROPOSAL_PATH.search(scope["path"]):
            await self.app(scope, receive, send)
            return
        if self._allows(scope):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response = JSONResponse({"error": "this client may not use proposals"}, status_code=403)
        await response(scope, receive, send)

    def _allows(self, scope: Scope) -> bool:
        client = scope.get("client")
        if not client:
            return False
        try:
            peer = _peer_address(client[0])
        except ValueError:
            return False
        if peer not in self.allowed:
            return False
        return not peer.is_loopback or _has_loopback_host(scope)


def _peer_address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Parse an IP address, reading an IPv4-mapped IPv6 one as IPv4."""
    address = ipaddress.ip_address(value)
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped
    return address


def _has_loopback_host(scope: Scope) -> bool:
    hosts = [value for key, value in scope.get("headers", []) if key.lower() == b"host"]
    if len(hosts) != 1:
        return False
    match = _HOST_HEADER.match(hosts[0].decode("latin-1"))
    if match is None:
        return False
    name = match["v6"] if match["v6"] is not None else match["name"]
    if name.lower() == "localhost":
        return True
    try:
        return _peer_address(name).is_loopback
    except ValueError:
        return False


class SafeErrorMiddleware:
    """Turn uncaught errors into a JSON body with secrets stripped."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            if started:
                raise
            response = error_response(exc)
            await response(scope, receive, send)


def create_app(settings: ServeSettings | None = None) -> FastAPI:
    """Build the FastAPI app. Tests pass ``settings`` with a mock source."""
    resolved = settings or ServeSettings(demo=True, no_llm=True)
    _validate_settings(resolved)
    # Not caught: without a policy the server must not start.
    policy = load_default_policy(
        allow_automation_apply=resolved.allow_automation_apply,
        extra_protected=resolved.protected_entities,
    )
    event_store, event_status = _open_event_log(resolved.events_db)
    # Disable, remove and reject work with applying turned off, so the flag does not
    # decide this: the policy is checked per action. Creating it does no I/O.
    # Demo mode has no log, so it has no gateway either.
    gateway = None if event_store is None else ActionGateway(event_store, policy)
    app = FastAPI(
        title="Xalet Energy",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(ProposalGuardMiddleware, write_clients=resolved.write_clients)
    app.add_middleware(IngressPathMiddleware)
    app.add_middleware(SafeErrorMiddleware)
    state = SessionState(
        runtime=runtime_from_startup(no_llm=resolved.no_llm, model=resolved.model)
    )
    app.state.settings = resolved
    app.state.session = state
    app.state.gateway = gateway

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "invalid request"}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": public_error(exc)}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def unhandled_error(_request: Request, exc: Exception) -> JSONResponse:
        return error_response(exc)

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        html = _INDEX_PATH.read_text(encoding="utf-8")
        ingress = safe_ingress_path(
            request.headers.get("X-Ingress-Path") or request.scope.get("root_path")
        )
        if ingress:
            html = html.replace(
                '<base href="./">',
                f'<base href="{escape(ingress + "/", quote=True)}">',
                1,
            )
        return HTMLResponse(html)

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        with state.lock:
            snapshot = state.snapshot
            runtime = state.runtime
        return {
            "status": "ok",
            "version": __version__,
            "source": source_mode(resolved),
            "no_llm": runtime.no_llm,
            "language": resolved.language,
            "llm_configured": llm_ready(runtime),
            "has_snapshot": snapshot is not None,
            "ask_enabled": _ask_enabled(snapshot, runtime),
            "llm": llm_status(runtime),
        }

    @app.get("/api/llm")
    async def llm_config() -> dict[str, Any]:
        with state.lock:
            runtime = state.runtime
        return llm_status(runtime)

    @app.post("/api/llm/ollama/discover")
    async def ollama_discover(payload: OllamaDiscoverRequest | None = None) -> dict[str, Any]:
        body = payload or OllamaDiscoverRequest()
        with state.lock:
            runtime = state.runtime
        try:
            result = await asyncio.to_thread(
                discover_ollama_models,
                body.base_url,
                runtime=runtime,
            )
        except LlmSetupError as exc:
            return JSONResponse(error_payload(exc), status_code=400)
        return scrub_payload(result)

    @app.post("/api/llm/test")
    async def llm_test(payload: CloudTestRequest) -> dict[str, Any]:
        extra = (payload.api_key,) if payload.api_key else ()
        with state.lock:
            runtime = state.runtime
            extra = extra + runtime.secrets()
        try:
            result = await asyncio.to_thread(
                test_cloud_connection,
                payload.provider,
                api_key=payload.api_key,
                runtime=runtime,
            )
        except LlmSetupError as exc:
            return JSONResponse(error_payload(exc, extra=extra), status_code=400)
        return scrub_payload(result, extra=extra)

    @app.post("/api/llm/apply")
    async def llm_apply(payload: LlmApplyRequest) -> dict[str, Any]:
        extra = (payload.api_key,) if payload.api_key else ()
        with state.lock:
            current = state.runtime
            extra = extra + current.secrets()
            try:
                updated = apply_runtime_config(
                    current,
                    provider=payload.provider,
                    model=payload.model,
                    ollama_base_url=payload.ollama_base_url,
                    api_key=payload.api_key,
                )
            except LlmSetupError as exc:
                return JSONResponse(error_payload(exc, extra=extra), status_code=400)
            state.runtime = updated
            resolved.no_llm = updated.no_llm
            resolved.model = updated.model
        status = llm_status(updated)
        if updated.no_llm:
            status["code"] = "apply_deterministic"
            status["message"] = "Deterministic mode is active for this session."
        else:
            status["code"] = "apply_model"
            status["params"] = {"model": updated.model}
            status["message"] = (
                f"Using {updated.model} for Analyze in this session. "
                "Ask uses the applied model after a snapshot exists."
            )
        return scrub_payload(status, extra=extra)

    @app.post("/api/analyze")
    async def analyze(payload: AnalyzeRequest | None = None) -> dict[str, Any]:
        body = payload or AnalyzeRequest()
        with state.lock:
            runtime = state.runtime
        no_llm = runtime.no_llm if body.no_llm is None else body.no_llm
        language: Language = body.language or resolved.language
        model = body.model if body.model is not None else runtime.model
        if no_llm and body.model is not None:
            raise ValueError("no_llm cannot be combined with model")
        if not no_llm and not _model_ready(model, runtime):
            raise ValueError(
                "missing model name: pass model or set ENERGY_ADVISOR_MODEL "
                "(for example ollama:llama3.2, openai:gpt-4o-mini, or "
                "anthropic:claude-sonnet-4-5)"
            )

        config, warnings, notes, discovered = await asyncio.to_thread(
            load_runtime_config, resolved
        )
        source = await asyncio.to_thread(open_source, resolved)
        # Runs beside the analysis. A scan still running when the analysis is done
        # gets SCAN_GRACE_SECONDS more before the report is returned without it.
        scan = asyncio.create_task(_scan_inventory(inventory_scanner(resolved, discovered)))
        try:
            climate = await _read_thermal_findings(
                climate_scanner(resolved, discovered), source, resolved.timezone
            )
            deps = AdvisorDeps(
                config=config,
                data_source=source,
                days=resolved.days,
                language=language,
                timezone=resolved.timezone,
                thermal_findings=climate.findings,
            )
            # Fill the cache before any follow-up so later questions reuse it.
            summary = await asyncio.to_thread(_warm_snapshot, deps, config)
            report: EnergyReport | None = None
            if not no_llm:
                report = await run_analysis(
                    config,
                    source,
                    days=resolved.days,
                    model=model,
                    language=language,
                    timezone=resolved.timezone,
                    timeout=resolved.timeout,
                    deps=deps,
                    ollama_base_url=runtime.ollama_base_url,
                    api_key=runtime.api_key_for(model),
                )
            inventory = await _finish_scan(scan)
            gas_m3 = (
                await _read_total_gas(inventory, source, climate.window)
                if climate.findings
                else None
            )
        finally:
            # No effect once the scan is done. After an error its result is dropped;
            # the worker thread finishes by itself and closes its own connections.
            scan.cancel()
            await asyncio.to_thread(close_source, source)

        if climate.failed:
            warnings = (*warnings, proposal_text("heating.history_unavailable", language))
        proposals = _build_proposals(inventory, deps, language, gas_m3, climate)
        related = await _read_related(related_reader(resolved), _action_targets(proposals))
        payloads = _proposal_payloads(proposals, policy, inventory, related)
        events_status, events_appended = await asyncio.to_thread(
            _record_created, event_store, event_status, proposals
        )
        automations = {
            item.id: item for item in proposals if isinstance(item, AutomationProposal)
        }
        # After the record, so that the versions include this analysis.
        payloads = await asyncio.to_thread(
            _with_approvals,
            payloads,
            automations,
            gateway if events_status == "ok" else None,
            event_store,
        )
        snapshot = AnalysisSnapshot(
            source=source_mode(resolved),
            language=language,
            no_llm=no_llm,
            model=None if no_llm else model,
            deps=deps,
            summary=summary,
            report=report,
            warnings=warnings,
            notes=notes,
            inventory=inventory,
            proposals=payloads,
            events_status=events_status,
            events_appended=events_appended,
            automations=automations,
        )
        with state.lock:
            state.snapshot = snapshot
        return snapshot_payload(snapshot)

    @app.post("/api/ask")
    async def ask(payload: AskRequest) -> dict[str, Any]:
        snapshot, runtime, language, model = _prepare_ask(state, payload)
        answer = await run_followup(
            payload.question,
            deps=snapshot.deps,
            report=snapshot.report,
            model=model,
            language=language,
            timeout=resolved.timeout,
            ollama_base_url=runtime.ollama_base_url,
            api_key=runtime.api_key_for(model),
        )
        return {
            "answer": _public_answer(answer, runtime),
            "language": language,
        }

    @app.post("/api/ask/stream")
    async def ask_stream(payload: AskRequest) -> StreamingResponse:
        """Stream honest Ask stages, then the guarded answer, as SSE."""

        async def events() -> AsyncIterator[str]:
            started = time.monotonic()
            try:
                snapshot, runtime, language, model = _prepare_ask(state, payload)
            except Exception as exc:
                yield _sse_event("error", {"error": _stream_error(exc, extra=())})
                return

            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            async def on_stage(stage: AskStage) -> None:
                await queue.put(
                    (
                        "stage",
                        {
                            "stage": stage,
                            "label": ask_stage_label(stage, language, model),
                            "model": model,
                            "language": language,
                        },
                    )
                )

            async def runner() -> None:
                try:
                    answer = await run_followup(
                        payload.question,
                        deps=snapshot.deps,
                        report=snapshot.report,
                        model=model,
                        language=language,
                        timeout=resolved.timeout,
                        ollama_base_url=runtime.ollama_base_url,
                        api_key=runtime.api_key_for(model),
                        on_stage=on_stage,
                    )
                    await queue.put(
                        (
                            "done",
                            {
                                "answer": _public_answer(answer, runtime),
                                "language": language,
                                "elapsed_seconds": round(time.monotonic() - started, 1),
                            },
                        )
                    )
                except Exception as exc:
                    await queue.put(
                        ("error", {"error": _stream_error(exc, extra=runtime.secrets())})
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(runner())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    event, data = item
                    yield _sse_event(event, data)
            finally:
                if not task.done():
                    task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers=_ASK_STREAM_HEADERS,
        )

    async def current_snapshot_automation(proposal_id: str) -> AutomationProposal | Response:
        """The proposal as last analysed. The client never sends one."""
        if event_status != "ok":
            code = "log_broken" if event_status == "chain_broken" else "log_unavailable"
            return _refusal(503, code)
        with state.lock:
            snapshot = state.snapshot
        if snapshot is not None:
            found = snapshot.automations.get(proposal_id)
            if found is not None:
                return found
            if any(item["id"] == proposal_id for item in snapshot.proposals):
                return _refusal(404, "unknown_proposal")  # a manual proposal
        return _refusal(409, "analysis_required")

    async def roll_back(
        action: Literal["disable", "remove"], proposal_id: str, request: Request
    ) -> Response:
        """Disable or remove. Works from the log alone, also with a broken hash chain."""
        body = await _action_body(request, VersionRequest, resolved)
        if isinstance(body, Response):
            return body
        if gateway is None or event_store is None:
            return _refusal(503, "log_unavailable")
        with state.lock:
            snapshot = state.snapshot
        if snapshot is None or proposal_id not in snapshot.automations:
            try:
                if not await asyncio.to_thread(event_store.events, proposal_id):
                    return _refusal(404, "unknown_proposal")
            except EventStoreError:
                pass  # the gateway still removes when the log cannot be read
        # Not checked against allowed_actions: the gateway accepts more, for orphans.
        act = gateway.disable if action == "disable" else gateway.remove
        return await _run_action(
            lambda: act(proposal_id, expected_version=body.expected_version)
        )

    @app.get("/api/proposals/history")
    async def proposal_history() -> dict[str, Any]:
        """What Xalet Energy manages and the latest events. Needs no analysis."""
        return await asyncio.to_thread(_history, event_store, gateway, event_status)

    @app.post("/api/proposals/{proposal_id}/approve")
    async def approve_proposal(proposal_id: str, request: Request) -> Response:
        body = await _action_body(request, ApproveRequest, resolved)
        if isinstance(body, Response):
            return body
        if not resolved.allow_automation_apply:
            return _refusal(403, "apply_disabled")
        proposal = await current_snapshot_automation(proposal_id)
        if isinstance(proposal, Response):
            return proposal
        assert gateway is not None  # there is one whenever the log is ok
        # Read again: the home may have changed since the analysis.
        inventory = await _scan_inventory(fresh_inventory_scanner(resolved))
        related = await _read_related(related_reader(resolved), _action_targets((proposal,)))
        return await _run_action(
            lambda: gateway.approve(
                proposal,
                digest=body.digest,
                expected_version=body.expected_version,
                inventory=inventory,
                related=related,
            ),
            applying=True,
        )

    @app.post("/api/proposals/{proposal_id}/reject")
    async def reject_proposal(proposal_id: str, request: Request) -> Response:
        body = await _action_body(request, VersionRequest, resolved)
        if isinstance(body, Response):
            return body
        proposal = await current_snapshot_automation(proposal_id)
        if isinstance(proposal, Response):
            return proposal
        assert gateway is not None
        return await _run_action(
            lambda: gateway.reject(proposal, expected_version=body.expected_version)
        )

    @app.post("/api/proposals/{proposal_id}/disable")
    async def disable_proposal(proposal_id: str, request: Request) -> Response:
        return await roll_back("disable", proposal_id, request)

    @app.post("/api/proposals/{proposal_id}/remove")
    async def remove_proposal(proposal_id: str, request: Request) -> Response:
        return await roll_back("remove", proposal_id, request)

    return app


def _refusal(status: int, code: str, message: str = "", **extra: Any) -> JSONResponse:
    error = message or _REFUSAL_MESSAGES.get(code, code)
    return JSONResponse({"error": error, "code": code, **extra}, status_code=status)


async def _action_body(
    request: Request, model: type[_Body], settings: ServeSettings
) -> _Body | JSONResponse:
    """The body of an action request, or why it is refused.

    A JSON content type is required, which another site cannot send without a preflight.
    """
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        return _refusal(415, "json_required")
    if settings.demo:
        return _refusal(403, "demo_mode")
    try:
        return model.model_validate_json(await request.body())
    except ValidationError:
        return _refusal(422, "invalid_request")


async def _run_action(
    act: Callable[[], GatewayResult], *, applying: bool = False
) -> JSONResponse:
    """Run a gateway call on a worker thread and turn its outcome into a response."""
    try:
        result = await asyncio.to_thread(act)
    except GatewayRefused as error:
        status = 409
        if error.code in _LOG_CODES:
            status = 503
        elif error.code in _HA_FAILURE_CODES:
            status = 502
        extra = {"copy_yaml": True} if applying and status == 502 else {}
        return _refusal(status, error.code, str(error), **extra)
    data = result.model_dump(mode="json")
    if result.code in _FAILED_APPLY_CODES:
        return JSONResponse({**data, "error": result.code, "copy_yaml": True}, status_code=502)
    # An apply that cannot be logged is an error. A disable or remove can be repeated.
    if applying and result.code == "outcome_not_logged":
        return JSONResponse({**data, "error": result.code}, status_code=503)
    return JSONResponse(data)


def run_server(settings: ServeSettings, *, host: str, port: int) -> None:
    """Start uvicorn for ``energy-advisor serve``."""
    import uvicorn

    # ``proxy_headers`` off: ``X-Forwarded-For`` must not replace the socket peer.
    uvicorn.run(
        create_app(settings), host=host, port=port, log_level="info", proxy_headers=False
    )


def source_mode(settings: ServeSettings) -> SourceMode:
    if settings.demo:
        return "demo"
    if settings.auto_discover:
        return "auto-discover"
    return "live"


def load_runtime_config(settings: ServeSettings) -> RuntimeConfig:
    """Load YAML, Energy Dashboard prefs, or the built-in demo config."""
    if settings.auto_discover:
        result = discover_from_env()
        if result.config is None:
            details = "; ".join(result.warnings) or "Energy Dashboard prefs are incomplete"
            raise ValueError(f"could not build a config from Energy Dashboard prefs: {details}")
        config = _apply_settings_overrides(result.config, settings)
        notes = notes_after_entity_overrides(
            result.notes,
            ev_charger_entity=settings.ev_charger_entity,
            battery_soc_entity=settings.battery_soc_entity,
        )
        return RuntimeConfig(config, result.warnings, notes, result.inventory)
    if settings.config_path is None:
        notes = (
            "Demo mode uses the built-in 7-day home. Energy Dashboard discovery did not run.",
        )
        config = _apply_settings_overrides(demo_advisor_config(), settings)
        return RuntimeConfig(config, notes=notes)
    path = settings.config_path
    if not path.is_file():
        raise ValueError(f"config file not found: {path}")
    try:
        config = load_config(path)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid config {path}: {public_error(exc)}") from exc
    return RuntimeConfig(_apply_settings_overrides(config, settings))


def _apply_settings_overrides(config: AdvisorConfig, settings: ServeSettings) -> AdvisorConfig:
    return apply_entity_overrides(
        config,
        ev_charger_entity=settings.ev_charger_entity,
        battery_soc_entity=settings.battery_soc_entity,
    )


def open_source(settings: ServeSettings) -> EnergyDataSource:
    if settings.source_factory is not None:
        return settings.source_factory()
    if settings.demo:
        return DemoDataSource()
    return HomeAssistantClient.from_env()


def close_source(source: EnergyDataSource) -> None:
    closer = getattr(source, "close", None)
    if callable(closer):
        closer()


def inventory_scanner(
    settings: ServeSettings, discovered: HomeInventory | None
) -> InventoryFactory:
    """Return the blocking call that yields this run's home inventory."""
    if settings.inventory_factory is not None:
        return settings.inventory_factory
    if settings.demo:
        return demo_home_inventory
    if settings.auto_discover:
        return lambda: discovered
    return scan_home_inventory_from_env


def fresh_inventory_scanner(settings: ServeSettings) -> InventoryFactory:
    """Return the blocking call that reads the home again, right before an apply.

    Unlike :func:`inventory_scanner`, auto-discover does not reuse an earlier scan.
    """
    if settings.inventory_factory is not None:
        return settings.inventory_factory
    if settings.demo:
        return demo_home_inventory
    return scan_home_inventory_from_env


def climate_scanner(
    settings: ServeSettings, discovered: HomeInventory | None
) -> InventoryFactory | None:
    """Return the blocking call that lists this run's climates, or ``None`` for no history."""
    if settings.climate_factory is not None:
        return settings.climate_factory
    if settings.demo:
        return demo_home_inventory
    if settings.inventory_factory is not None:
        # An injected home is not the one the environment credentials point at.
        return None
    if settings.auto_discover:
        # Discovery has already scanned the home, so there is nothing to wait for. A
        # failed scan is already shown as an unavailable home scan.
        return None if discovered is None else lambda: discovered
    return scan_climate_inventory_from_env


def related_reader(settings: ServeSettings) -> RelatedReader | None:
    """Return the blocking related-automation read, or ``None`` to leave all unchecked."""
    if settings.related_factory is not None:
        return settings.related_factory
    if settings.demo:
        return demo_related_automations
    if settings.inventory_factory is not None:
        # An injected home is not the one the environment credentials point at.
        return None
    return read_related_automations_from_env


async def _read_related(
    read: RelatedReader | None, entity_ids: Sequence[str]
) -> Mapping[str, tuple[str, ...]]:
    """Run ``read`` off the event loop for at most ``RELATED_WAIT_SECONDS``.

    Without an answer every entity stays unchecked. It runs on a daemon thread, not
    in the loop's executor, so a hung read never delays server shutdown.
    """
    if read is None or not entity_ids:
        return {}
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[Mapping[str, tuple[str, ...]]] = loop.create_future()

    def run() -> None:
        found: Mapping[str, tuple[str, ...]] = {}
        try:
            found = dict(read(entity_ids))
        except Exception as exc:
            # The message could name automations, so only the type is logged.
            _LOGGER.warning("related automation read failed: %s", type(exc).__name__)
        try:
            loop.call_soon_threadsafe(answer.set_result, found)
        except RuntimeError:
            pass  # the loop closed while this was still reading

    threading.Thread(target=run, name="related-automations", daemon=True).start()
    done, _ = await asyncio.wait({answer}, timeout=RELATED_WAIT_SECONDS)
    if done:
        return answer.result()
    _LOGGER.warning(
        "related automation read did not finish within %g s; continuing without it",
        RELATED_WAIT_SECONDS,
    )
    return {}


@dataclass(frozen=True, slots=True)
class _ClimateRead:
    """What the climate history gave. ``failed`` when it could not be read at all.

    ``read`` holds the climates whose history was read, ``None`` when this run has
    no history source.
    """

    findings: tuple[Finding, ...] = ()
    window: tuple[datetime, datetime] | None = None
    limits: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    failed: bool = False
    read: frozenset[str] | None = None


async def _read_thermal_findings(
    scan: InventoryFactory | None, source: EnergyDataSource, timezone: str | None
) -> _ClimateRead:
    """Heating findings and setpoint limits from climate history.

    Unavailable climates are read too: their past week is still evidence. A
    failure never fails the analysis, it only leaves these out.
    """
    if scan is None or not isinstance(source, ClimateHistorySource):
        return _ClimateRead()
    try:
        inventory = await asyncio.wait_for(asyncio.to_thread(scan), CLIMATE_LIST_WAIT_SECONDS)
        if inventory is None:  # the scan failed and has logged why
            return _ClimateRead(failed=True, read=frozenset())
        entity_ids = [item.entity_id for item in inventory.entities if item.domain == "climate"]
        if not entity_ids:
            return _ClimateRead(read=frozenset())
        # The demo week is fixed and naive.
        now = (
            DEMO_END
            if isinstance(source, DemoDataSource)
            else datetime.now(resolve_timezone(timezone))
        )
        window = climate_window(now)
        histories = await asyncio.to_thread(source.fetch_climate_history, *window, entity_ids)
        return _ClimateRead(
            findings=tuple(detect_thermal_findings(histories, now)),
            window=window,
            limits=setpoint_limits(histories, now),
            read=frozenset(histories),
        )
    except Exception as exc:
        # The message could quote raw state data, so only the type is logged.
        _LOGGER.warning("climate history skipped: %s", type(exc).__name__)
        return _ClimateRead(failed=True, read=frozenset())


async def _read_total_gas(
    inventory: HomeInventory | None,
    source: EnergyDataSource,
    window: tuple[datetime, datetime] | None,
) -> float | None:
    """Gas used over ``window``, when the home has exactly one m³ gas meter.

    The read is bounded by the source. A failure only leaves the figure out.
    """
    if inventory is None or window is None or not isinstance(source, MeterHistorySource):
        return None
    meters = inventory.by_capability("gas")
    if len(meters) != 1:
        return None
    meter = meters[0]
    # A ``measurement`` sensor is not a cumulative meter, so its steps mean nothing.
    if not is_cubic_metres(meter.unit_of_measurement) or (
        meter.state_class or ""
    ).startswith("measurement"):
        return None
    try:
        readings = await asyncio.to_thread(source.fetch_meter_history, *window, meter.entity_id)
        return total_gas_m3(readings, *window)
    except Exception as exc:
        _LOGGER.warning("gas history skipped: %s", type(exc).__name__)
        return None


async def _scan_inventory(scan: InventoryFactory) -> HomeInventory | None:
    """Run ``scan`` off the event loop. A failure never fails the analysis."""
    try:
        return await asyncio.to_thread(scan)
    except Exception as exc:
        # The message could quote raw state data, so only the type is logged.
        _LOGGER.warning("home inventory scan failed: %s", type(exc).__name__)
        return None


async def _finish_scan(scan: asyncio.Task[HomeInventory | None]) -> HomeInventory | None:
    """Return the scan result, or ``None`` if it needs more than the grace period."""
    done, _ = await asyncio.wait({scan}, timeout=SCAN_GRACE_SECONDS)
    if done:
        return scan.result()
    _LOGGER.warning(
        "home inventory scan did not finish within %g s; continuing without it",
        SCAN_GRACE_SECONDS,
    )
    return None


def _build_proposals(
    inventory: HomeInventory | None,
    deps: AdvisorDeps,
    language: Language,
    gas_m3: float | None,
    climate: _ClimateRead,
) -> tuple[Proposal, ...]:
    """Build the proposals, or none if that fails."""
    try:
        findings = [
            Finding(
                code=view.code,
                severity=view.severity,
                title=view.title,
                evidence=view.evidence,
                estimated_impact_eur=(
                    None
                    if view.estimated_impact_eur is None
                    else float(view.estimated_impact_eur)
                ),
            )
            for view in deps.findings()
        ]
        return build_proposals(
            inventory,
            findings,
            deps.config.tariff,
            language=language,
            total_gas_m3=gas_m3,
            setpoint_limits=climate.limits,
            history_read=climate.read,
        )
    except Exception as exc:
        _LOGGER.warning("proposal generation failed: %s", type(exc).__name__)
        return ()


def _action_targets(proposals: Sequence[Proposal]) -> tuple[str, ...]:
    """The entities that any proposed automation would act on, by entity id."""
    return tuple(
        sorted(
            {
                action.entity_id
                for proposal in proposals
                for spec in proposal.automations
                for action in spec.actions
            }
        )
    )


def _proposal_payloads(
    proposals: Sequence[Proposal],
    policy: Policy,
    inventory: HomeInventory | None,
    related: Mapping[str, tuple[str, ...]],
) -> tuple[dict[str, Any], ...]:
    """Serialise the proposals, or none if that fails."""
    try:
        return tuple(
            _proposal_payload(proposal, policy, inventory, related) for proposal in proposals
        )
    except Exception as exc:
        _LOGGER.warning("proposal generation failed: %s", type(exc).__name__)
        return ()


def _proposal_payload(
    proposal: Proposal,
    policy: Policy,
    inventory: HomeInventory | None,
    related: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """One proposal as JSON. ``yaml`` is ``None`` for manual proposals."""
    data = _jsonable(proposal.model_dump(mode="python"))
    # The detector's note is raw English, not meant for display.
    data["evidence"].pop("note", None)
    data["yaml"] = (
        render_yaml(proposal.automations) if isinstance(proposal, AutomationProposal) else None
    )
    data.update(_assessment(proposal, policy, inventory, related))
    return data


def _assessment(
    proposal: Proposal,
    policy: Policy,
    inventory: HomeInventory | None,
    related: Mapping[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Policy and constraint results. Blocked if either cannot be computed."""
    try:
        decision = evaluate(proposal, policy)
        report = run_constraints(proposal, inventory=inventory, related=related)
        return {
            "policy": decision.model_dump(mode="json"),
            "constraints": report.model_dump(mode="json"),
        }
    except Exception as exc:
        _LOGGER.warning("proposal evaluation failed: %s", type(exc).__name__)
        failed = PolicyDecision(
            outcome="blocked", reasons=(PolicyReason(code="evaluation_failed"),)
        )
        return {"policy": failed.model_dump(mode="json"), "constraints": None}


def _with_approvals(
    payloads: Sequence[dict[str, Any]],
    automations: Mapping[str, AutomationProposal],
    gateway: ActionGateway | None,
    store: EventStore | None,
) -> tuple[dict[str, Any], ...]:
    """Add ``approval`` to every payload: ``None`` when nothing can be done with it."""
    return tuple(
        {**data, "approval": _approval(data, automations.get(data["id"]), gateway, store)}
        for data in payloads
    )


def _approval(
    data: Mapping[str, Any],
    proposal: AutomationProposal | None,
    gateway: ActionGateway | None,
    store: EventStore | None,
) -> dict[str, Any] | None:
    """Digest, version, state and actions of one automation proposal.

    ``None`` for a manual proposal, without a gateway, or if any of it cannot be read.
    The gateway checks everything again before it acts.
    """
    if proposal is None or gateway is None or store is None:
        return None
    try:
        # Asked before and after the read, so an apply that ends meanwhile is not
        # reported as interrupted.
        busy = gateway.in_flight(proposal.id)
        events: tuple[ProposalEvent, ...] = store.events(proposal.id)
        busy = gateway.in_flight(proposal.id) or busy
        state = proposal_state(events, payload_hash=payload_hash(proposal), in_flight=busy)
        approvable = (
            data["policy"]["outcome"] == "approval_required"
            and data["constraints"] is not None
            and data["constraints"]["verdict"] == "allowed"
        )
        return {
            "digest": approval_digest(planned_writes(proposal)),
            "version": events[-1].version if events else 0,
            "state": state,
            "actions": [
                action for action in allowed_actions(state) if action != "approve" or approvable
            ],
        }
    except Exception as exc:
        _LOGGER.warning("approval data unavailable: %s", type(exc).__name__)
        return None


def _history(
    store: EventStore | None, gateway: ActionGateway | None, status: EventStatus
) -> dict[str, Any]:
    """The history payload, from the log alone. Ids, times and hashes only.

    A broken hash chain is reported in ``status`` and hides nothing that can still be
    read, so that disable and remove stay reachable. Both lists are empty without a
    readable log.
    """
    if store is None or gateway is None:
        return {"status": status, "managed": [], "events": []}
    try:
        # The chain may have broken since startup.
        if status == "ok" and store.verify_chain() is not None:
            status = "chain_broken"
        events = store.events()
        managed = _managed(events, store, gateway)
    except EventStoreError as error:
        _LOGGER.warning("event history unavailable: %s", type(error).__name__)
        return {"status": "unavailable", "managed": [], "events": []}
    return {
        "status": status,
        "managed": managed,
        "events": [
            {
                "time": item.created_at,
                "type": item.type,
                "proposal_id": item.proposal_id,
                "hash": item.payload_hash[:_SHORT_HASH_CHARS],
            }
            for item in reversed(events[-_HISTORY_EVENTS:])
        ],
    }


def _managed(
    events: Sequence[ProposalEvent], store: EventStore, gateway: ActionGateway
) -> list[dict[str, Any]]:
    """Every managed proposal in the whole log, the most recently changed first."""
    by_proposal: dict[str, list[ProposalEvent]] = {}
    for event in reversed(events):
        by_proposal.setdefault(event.proposal_id, []).append(event)
    managed: list[dict[str, Any]] = []
    for proposal_id, newest_first in by_proposal.items():
        own: Sequence[ProposalEvent] = newest_first[::-1]
        state = proposal_state(own, payload_hash=None, in_flight=False)
        if state == "interrupted":
            # It may be applying now, or have finished since the log was read.
            busy = gateway.in_flight(proposal_id)
            own = store.events(proposal_id)
            busy = gateway.in_flight(proposal_id) or busy
            state = proposal_state(own, payload_hash=None, in_flight=busy)
        if state in _MANAGED_STATES:
            managed.append(
                {
                    "proposal_id": proposal_id,
                    "state": state,
                    "version": own[-1].version,
                    # The approval digest, whatever was analysed since.
                    "hash": next(
                        item.payload_hash
                        for item in reversed(own)
                        if item.type != "proposal_created"
                    )[:_SHORT_HASH_CHARS],
                    "actions": list(allowed_actions(state)),
                }
            )
    return managed


def _open_event_log(path: Path | None) -> tuple[EventStore | None, EventStatus]:
    """Open and verify the event log once.

    A store with a broken chain is still returned, so that disable and remove work.
    Only ``ok`` allows recording an analysis, approve or reject.
    """
    if path is None:
        return None, "disabled"
    try:
        store = EventStore(path)
        broken_at = store.verify_chain()
    except Exception as exc:
        _LOGGER.warning("event log unavailable: %s", type(exc).__name__)
        return None, "unavailable"
    if broken_at is not None:
        _LOGGER.warning("event log hash chain is broken; approve and reject are blocked")
        return store, "chain_broken"
    return store, "ok"


def _record_created(
    store: EventStore | None, status: EventStatus, proposals: Sequence[Proposal]
) -> tuple[EventStatus, int]:
    """Log each new proposal once; return the status and the number of rows added.

    Without a usable log, ``status`` says why. A failure never fails the analysis.
    """
    if store is None or status != "ok":
        return status, 0
    try:
        appended = store.record_created((item.id, payload_hash(item)) for item in proposals)
    except Exception as exc:
        _LOGGER.warning("event log write failed: %s", type(exc).__name__)
        return "unavailable", 0
    return "ok", appended


def _inventory_payload(inventory: HomeInventory | None) -> dict[str, Any]:
    """Scan status and entity counts. Never entity ids or names."""
    status: InventoryStatus = "unavailable" if inventory is None else "scanned"
    return {
        "status": status,
        "counted": 0 if inventory is None else len(inventory.entities),
        "by_capability": {} if inventory is None else inventory.counts(),
    }


def snapshot_payload(snapshot: AnalysisSnapshot) -> dict[str, Any]:
    """JSON-ready analysis payload. Decimal values stay exact strings."""
    metrics = snapshot.deps.period_metrics()
    summary = snapshot.summary
    payload: dict[str, Any] = {
        "mode": "deterministic" if snapshot.no_llm else "llm",
        "source": snapshot.source,
        "language": snapshot.language,
        "period_days": snapshot.deps.days,
        "ask_enabled": (not snapshot.no_llm) and llm_is_configured(snapshot.model),

        "metrics": {
            "period_days": metrics.period_days,
            "total_import_kwh": decimal_json(metrics.total_import_kwh),
            "total_export_kwh": decimal_json(metrics.total_export_kwh),
            "solar_kwh": _optional_engine_decimal(summary.solar_kwh),
            "self_consumption_pct": (
                None
                if metrics.self_consumption_pct is None
                else decimal_json(metrics.self_consumption_pct)
            ),
            "import_cost_eur": decimal_json(metrics.import_cost_eur),
            "export_credit_eur": decimal_json(metrics.export_credit_eur),
            "total_cost_eur": decimal_json(metrics.total_cost_eur),
            "missing_import_hours": metrics.missing_import_hours,
            "missing_price_hours": metrics.missing_price_hours,
            "points_count": metrics.points_count,
        },
        "summary": {
            "import_kwh": decimal_json(decimal_from_engine(summary.import_kwh)),
            "export_kwh": _optional_engine_decimal(summary.export_kwh),
            "solar_kwh": _optional_engine_decimal(summary.solar_kwh),
            "ev_charge_kwh": _optional_engine_decimal(summary.ev_charge_kwh),
            "self_consumption_ratio": (
                None
                if summary.self_consumption_ratio is None
                else decimal_json(decimal_from_engine(summary.self_consumption_ratio))
            ),
            "import_cost_eur": decimal_json(decimal_from_engine(summary.import_cost_eur)),
            "export_credit_eur": decimal_json(decimal_from_engine(summary.export_credit_eur)),
            "net_energy_cost_eur": decimal_json(decimal_from_engine(summary.net_energy_cost_eur)),
            "points_count": summary.points_count,
            "missing_import_hours": summary.missing_import_hours,
            "missing_price_hours": summary.missing_price_hours,
        },
        "findings": [
            _jsonable(finding.model_dump(mode="python")) for finding in snapshot.deps.findings()
        ],
        "sensor_health": _jsonable(snapshot.deps.sensor_health().model_dump(mode="python")),
        "report": (
            None
            if snapshot.report is None
            else _jsonable(snapshot.report.model_dump(mode="python"))
        ),
        "proposals": list(snapshot.proposals),
        "events": {"status": snapshot.events_status, "appended": snapshot.events_appended},
        "inventory": _inventory_payload(snapshot.inventory),
        "warnings": [public_error(RuntimeError(item)) for item in snapshot.warnings],
        "notes": [public_error(RuntimeError(item)) for item in snapshot.notes],
    }
    return payload


def llm_is_configured(model: str | None = None) -> bool:
    """Return whether a model spec and any required cloud key are present."""
    raw = model if model is not None else os.environ.get("ENERGY_ADVISOR_MODEL")
    if raw is None or not str(raw).strip() or ":" not in str(raw):
        return False
    prefix, _, model_id = str(raw).strip().partition(":")
    prefix = prefix.strip().lower()
    if not model_id.strip():
        return False
    if prefix == "ollama":
        return True
    if prefix == "openai":
        return bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if prefix == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    return False


def _model_ready(model: str | None, runtime: RuntimeLlm) -> bool:
    raw = model if model is not None else runtime.model
    if raw is None or not str(raw).strip() or ":" not in str(raw):
        return False
    prefix, _, model_id = str(raw).strip().partition(":")
    prefix = prefix.strip().lower()
    if not model_id.strip():
        return False
    if prefix == "ollama":
        return True
    if prefix == "openai":
        return bool(runtime.openai_api_key)
    if prefix == "anthropic":
        return bool(runtime.anthropic_api_key)
    return False


def _ask_enabled(snapshot: AnalysisSnapshot | None, runtime: RuntimeLlm) -> bool:
    return bool(snapshot is not None and not runtime.no_llm and llm_ready(runtime))


def _prepare_ask(
    state: SessionState,
    payload: AskRequest,
) -> tuple[AnalysisSnapshot, RuntimeLlm, Language, str]:
    """Validate Ask preconditions. Shared by ``/api/ask`` and ``/api/ask/stream``."""
    with state.lock:
        snapshot = state.snapshot
        runtime = state.runtime
    if snapshot is None:
        raise ValueError("no analysis snapshot: run analysis before asking a question")
    if runtime.no_llm:
        raise ValueError(
            "follow-up questions need the language-model advisor; --no-llm is active"
        )
    language: Language = payload.language or snapshot.language
    model = payload.model if payload.model is not None else runtime.model or snapshot.model
    if not _model_ready(model, runtime):
        raise ValueError(
            "missing model name: pass model or set ENERGY_ADVISOR_MODEL "
            "(for example ollama:llama3.2, openai:gpt-4o-mini, or "
            "anthropic:claude-sonnet-4-5)"
        )
    if model is None:
        raise ValueError(
            "missing model name: pass model or set ENERGY_ADVISOR_MODEL "
            "(for example ollama:llama3.2, openai:gpt-4o-mini, or "
            "anthropic:claude-sonnet-4-5)"
        )
    return snapshot, runtime, language, model


def _public_answer(answer: str, runtime: RuntimeLlm) -> str:
    if _contains_secret(answer, extra=runtime.secrets()):
        return redact_secrets(public_error(RuntimeError(answer)), extra=runtime.secrets())
    return answer


def ask_stage_label(stage: AskStage, language: Language, model: str | None) -> str:
    """Return a localized, honest label for one Ask harness stage."""
    template = _ASK_STAGE_LABELS[language][stage]
    return template.format(model=model or "model")


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream_error(exc: BaseException, extra: tuple[str, ...] = ()) -> str:
    """Return a secret-redacted Ask stream error. Unexpected failures stay generic."""
    if isinstance(exc, RequestValidationError):
        return "invalid request"
    if isinstance(exc, StarletteHTTPException):
        return redact_secrets(public_error(exc), extra=extra)
    if isinstance(exc, LlmSetupError):
        return redact_secrets(str(exc).strip() or exc.__class__.__name__, extra=extra)
    if isinstance(exc, _RUNTIME_ERRORS):
        return redact_secrets(public_error(exc), extra=extra)
    _log_unexpected(exc)
    return "internal server error"


def safe_ingress_path(value: str | None) -> str:
    """Return a safe Ingress prefix, or ``""`` when the header is unusable."""
    if value is None:
        return ""
    cleaned = value.strip()
    if not cleaned.startswith("/") or cleaned.startswith("//"):
        return ""
    if "\\" in cleaned or ".." in cleaned:
        return ""
    if _INGRESS_PATH.fullmatch(cleaned) is None:
        return ""
    return cleaned.rstrip("/")


def error_response(exc: BaseException) -> JSONResponse:
    """Return a safe JSON error. Runtime failures are 400; others are 500."""
    if isinstance(exc, RequestValidationError):
        return JSONResponse({"error": "invalid request"}, status_code=422)
    if isinstance(exc, StarletteHTTPException):
        return JSONResponse({"error": public_error(exc)}, status_code=exc.status_code)
    if isinstance(exc, LlmSetupError):
        return JSONResponse(error_payload(exc), status_code=400)
    if isinstance(exc, _RUNTIME_ERRORS):
        return JSONResponse({"error": public_error(exc)}, status_code=400)
    _log_unexpected(exc)
    return JSONResponse({"error": "internal server error"}, status_code=500)


def _warm_snapshot(deps: AdvisorDeps, config: AdvisorConfig) -> EnergySummary:
    """Fetch and cache the analysis window off the event loop."""
    deps.period_metrics()
    deps.findings()
    deps.sensor_health()
    return calculate_energy_summary(deps.hourly_points(), config.tariff)


def _log_unexpected(exc: BaseException) -> None:
    """Log an unexpected failure with secrets stripped from the traceback."""
    detail = "".join(traceback.format_exception(exc))
    _LOGGER.error("unexpected server error: %s", redact_secrets(detail))


def public_error(exc: BaseException) -> str:
    """Return an error string that does not include environment secrets."""
    message = redact_secrets(str(exc).strip() or exc.__class__.__name__)
    if "Traceback" in message:
        message = message.split("Traceback", 1)[0].strip() or exc.__class__.__name__
    return message


def redact_secrets(message: str, extra: tuple[str | None, ...] = ()) -> str:
    """Replace environment secrets in ``message`` with ``[REDACTED]``."""
    extras = tuple(item for item in extra if item)
    return redact_env_secrets(message, extra=extras)


def _validate_settings(settings: ServeSettings) -> None:
    if settings.demo and settings.auto_discover:
        raise ValueError("--demo cannot be combined with --auto-discover")
    if settings.demo and settings.events_db is not None:
        raise ValueError("--demo cannot be combined with --events-db")
    if settings.config_path is not None and settings.auto_discover:
        raise ValueError("--config cannot be combined with --auto-discover")
    if not settings.demo and settings.config_path is None and not settings.auto_discover:
        raise ValueError("missing --config: pass a YAML path, use --demo, or use --auto-discover")
    if settings.language not in ("en", "es"):
        raise ValueError("language must be 'en' or 'es'")
    if settings.days < 1:
        raise ValueError("days must be at least 1")
    for client in settings.write_clients:
        try:
            _peer_address(client)
        except ValueError:
            raise ValueError(f"--write-client must be an IP address, got {client!r}") from None
    if settings.timezone is not None:
        from energy_advisor.agent.deps import resolve_timezone

        resolve_timezone(settings.timezone)


def _optional_engine_decimal(value: float | None) -> str | None:
    converted = optional_decimal(value)
    if converted is None:
        return None
    return decimal_json(converted)


def _jsonable(value: Any) -> Any:
    from datetime import datetime
    from decimal import Decimal

    if isinstance(value, Decimal):
        return decimal_json(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _contains_secret(text: str, extra: tuple[str, ...] = ()) -> bool:
    env_hit = any(
        secret in text
        for name in _SECRET_ENV_VARS
        if (secret := os.environ.get(name, "").strip())
    )
    return env_hit or any(secret in text for secret in extra if secret)
