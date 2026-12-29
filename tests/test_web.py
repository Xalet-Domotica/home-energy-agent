"""Local web UI, Ingress routing, and serve CLI. No live HA or real LLM."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import httpx
import pydantic_ai.models as pydantic_models
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.messages import ModelMessage, TextPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.agent.models import EnergyReport
from energy_advisor.cli import build_parser, main
from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.constraints.engine import ConstraintResult
from energy_advisor.demo_data import (
    DemoDataSource,
    demo_advisor_config,
    demo_entity_registry,
    demo_home_inventory,
    demo_inventory_states,
    demo_related_automations,
)
from energy_advisor.discovery import DiscoveryResult
from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    build_proposals,
    payload_hash,
)
from energy_advisor.events import EventStore, EventStoreError, EventType
from energy_advisor.gateway.digest import approval_digest, planned_writes
from energy_advisor.gateway.executor import ProposalState, allowed_actions
from energy_advisor.ha_client import HomeAssistantClient
from energy_advisor.inventory.models import HomeInventory
from energy_advisor.inventory.transport import _READ_ONLY_COMMANDS
from energy_advisor.policy import PolicyReason
from energy_advisor.web.app import (
    ServeSettings,
    _read_related,
    create_app,
    run_server,
    safe_ingress_path,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"
INDEX_HTML = (
    Path(__file__).resolve().parents[1] / "src" / "energy_advisor" / "web" / "index.html"
)


@pytest.fixture(autouse=True)
def _offline_pydantic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pydantic_models, "ALLOW_MODEL_REQUESTS", False)


@pytest.fixture(autouse=True)
def _no_home_assistant_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without credentials the --config inventory scan stops before any network call.
    for name in ("HA_URL", "HA_TOKEN", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)


class CountingSource(DemoDataSource):
    """Demo source that counts fetches so cache tests can see them."""

    def __init__(self) -> None:
        self.hourly_calls = 0
        self.status_calls = 0

    def fetch_hourly_points(self, start, end, entities):  # type: ignore[no-untyped-def]
        self.hourly_calls += 1
        return super().fetch_hourly_points(start, end, entities)

    def fetch_entity_statuses(self, entities):  # type: ignore[no-untyped-def]
        self.status_calls += 1
        return super().fetch_entity_statuses(entities)


def _demo_settings(**overrides: object) -> ServeSettings:
    values: dict[str, object] = {"demo": True, "no_llm": True, "language": "en"}
    values.update(overrides)
    return ServeSettings(**values)  # type: ignore[arg-type]


def _client(settings: ServeSettings | None = None) -> TestClient:
    return TestClient(create_app(settings or _demo_settings()))


def _tool_returns(messages: list[ModelMessage]) -> dict[str, object]:
    found: dict[str, object] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name != "final_result":
                found[part.tool_name] = part.content
    return found


def _offline_report_model() -> FunctionModel:
    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart("Demo week totals from the deterministic engine.")])

    return FunctionModel(script)


def _offline_qa_model(
    answer: str = "Grid import matches the cached period metrics.",
) -> FunctionModel:
    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        if len(returns) < 4:
            pending = [
                name
                for name in (
                    "get_tariff_and_setup",
                    "get_period_metrics",
                    "get_detected_findings",
                    "get_sensor_health",
                )
                if name not in returns
            ]
            return ModelResponse(parts=[ToolCallPart(pending[0], {})])
        return ModelResponse(parts=[TextPart(answer)])

    return FunctionModel(script)


def _live_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.startswith("/api/states/"):
        entity_id = request.url.path.rsplit("/", 1)[-1]
        unit = "EUR/kWh" if "price" in entity_id else "kWh"
        return httpx.Response(
            200,
            json={
                "entity_id": entity_id,
                "state": "0.18" if "price" in entity_id else "10.0",
                "last_updated": "2026-06-22T00:00:00+00:00",
                "attributes": {"unit_of_measurement": unit},
            },
        )
    if request.url.path.startswith("/api/history/period/"):
        return httpx.Response(200, json=[])
    raise AssertionError(f"unexpected path {request.url.path}")


def test_index_serves_self_contained_ui() -> None:
    response = _client().get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert "<title>Xalet Energy</title>" in body
    assert 'id="title">Xalet Energy</h1>' in body
    assert "Home Energy Advisor" not in body
    assert "Run / Refresh Analysis" in body
    assert "./api/analyze" in body
    assert "./api/ask" in body
    assert "./api/ask/stream" in body
    assert "./api/health" in body
    assert "./api/llm" in body
    assert "./api/llm/ollama/discover" in body
    assert "./api/llm/test" in body
    assert "./api/llm/apply" in body
    assert "Test connection &amp; detect models" in body
    assert "Deterministic (No LLM)" in body
    assert "cdn." not in body.lower()
    assert "innerHTML" not in body
    assert "textContent" in body
    assert "#1d4ed8" in body
    assert "#ea580c" in body
    assert "dashed" not in body
    assert "dotted" not in body
    assert "overflow-wrap: anywhere" in body
    assert "word-break: break-word" in body
    assert 'id="discovery-notes"' in body
    assert "Discovery notes" in body
    assert "Notas de descubrimiento" in body
    assert 'id="warnings"' in body
    assert 'id="notes"' not in body
    assert 'id="chat-thread"' in body
    assert 'id="clear-chat-btn"' in body
    assert "Clear chat" in body
    assert "Limpiar chat" in body
    assert "How would I save money and why?" in body
    assert "Why did overnight usage spike?" in body
    assert "showBanner(t(\"asking\")" not in body
    assert "AbortController" in body
    assert "Math.floor((Date.now() - started) / 1000)" in body
    assert 'replace(/\\r\\n/g, "\\n")' in body
    assert "decoder.decode()" in body
    assert "handleSseEvent" in body
    report_at = body.index('id="report"')
    notes_at = body.index('id="discovery-notes"')
    health_at = body.index('id="health-panel"')
    findings_at = body.index('id="findings-panel"')
    ask_at = body.index('id="chat-thread"')
    assert report_at < notes_at
    assert health_at < findings_at < ask_at
    assert '<details class="discovery-notes hidden" id="findings-panel">' in body
    assert 'id="findings-heading">Deterministic findings</summary>' in body
    assert "Hallazgos deterministas" in body
    assert 'id="summary-text"' in body
    assert "summary-note" in body
    assert "Overnight EV charging" in body
    assert "Carga nocturna del VE" in body


def test_findings_render_inside_a_closed_details_toggle() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    findings_tag = html.split('id="findings-panel"', 1)[0].rsplit("<", 1)[-1]
    assert findings_tag.startswith("details ")
    assert " open" not in findings_tag
    render = html.split("function renderSnapshot(payload)")[1].split(
        "function localizedProbe"
    )[0]
    assert "els.findingsPanel.open = false" in render
    assert 't("findings") + " (" + String(count) + ")"' in html
    assert "els.findingsPanel.classList.add(\"hidden\")" in render
    assert 'setText(empty, t("none"))' not in render.split("clearNode(els.findings)")[1]


def test_health_panel_hides_when_there_is_no_anomaly() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    helper = html.split("function healthAnomalies(payload)")[1].split(
        "function renderMessages"
    )[0]
    assert "missing_import_hours" in helper
    assert "missing_price_hours" in helper
    assert "unavailable_sensors" in helper
    assert "data_gaps" in helper
    render = html.split("function renderSnapshot(payload)")[1].split(
        "function localizedProbe"
    )[0]
    health_render = render.split("clearNode(els.health)")[1].split("clearNode(els.findings)")[0]
    assert 'els.healthPanel.classList.add("hidden")' in health_render
    assert "anomalies.missingImport > 0" in health_render
    assert "anomalies.missingPrice > 0" in health_render
    assert "anomalies.unavailable.length" in health_render
    assert 't("none")' not in health_render
    assert "missing_import_hours || 0" not in health_render


def test_summary_formatting_splits_paragraphs_and_callout_notes() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "function renderSummary(text)" in html
    assert "function summaryBlocks(text)" in html
    assert "function extractSummaryNote(text)" in html
    assert "function appendInlineMarkdown(parent, text)" in html
    assert 'block.type === "note" ? "aside" : "p"' in html
    assert 'node.className = "summary-note"' in html
    blocks = html.split("function summaryBlocks(text)")[1].split("function renderSummary")[0]
    assert r'replace(/\r\n/g, "\n")' in blocks
    assert r"/^\s*[-*]\s+/" in blocks
    note = html.split("function extractSummaryNote(text)")[1].split(
        "function summaryBlocks"
    )[0]
    assert "Overnight EV charging" in note
    assert "Carga nocturna del VE" in note
    assert 'before.endsWith("**")' in note
    assert ".discovery-notes > div" in html
    inline = html.split("function appendInlineMarkdown(parent, text)")[1].split(
        "function extractSummaryNote"
    )[0]
    assert r"/\*\*([^*]+)\*\*/g" in inline
    assert 'document.createElement("strong")' in inline
    assert "innerHTML" not in html
    render = html.split("function renderSnapshot(payload)")[1].split(
        "function localizedProbe"
    )[0]
    assert "renderSummary(report.summary)" in render
    assert "setText(els.summaryText, report.summary)" not in html


def _ui_helper_source(*names: str) -> str:
    html = INDEX_HTML.read_text(encoding="utf-8")
    chunks: list[str] = []
    for name in names:
        start = html.index(f"function {name}")
        nxt = html.find("\n    function ", start + 1)
        chunks.append(html[start:] if nxt == -1 else html[start:nxt])
    return "\n".join(chunks)


def test_ui_helpers_split_summary_notes_and_detect_health_anomalies() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute the Ingress UI helpers")
    source = _ui_helper_source("extractSummaryNote", "summaryBlocks", "healthAnomalies")
    program = (
        source
        + """
const blocks = summaryBlocks(
  "This report covers 7 days.\\n\\n- Keep the heater off.\\n- Shift laundry.\\n\\n" +
  "The net cost paid is 5.01 euros. Overnight EV charging on 2026-12-20: " +
  "overnight grid import rose because the EV charger was running."
);
const spanish = extractSummaryNote(
  "El coste neto pagado es 5.01 euros. Carga nocturna del VE el 2026-12-20: " +
  "la importación nocturna subió porque el cargador del VE estaba en marcha."
);
const bolded = extractSummaryNote(
  "The net cost paid is 5.01 euros. **Overnight EV charging on 2026-12-20:** " +
  "overnight grid import rose because the EV charger was running."
);
const boldedSpanish = extractSummaryNote(
  "El coste neto pagado es 5.01 euros. **Carga nocturna del VE el 2026-12-20:** " +
  "la importación nocturna subió porque el cargador del VE estaba en marcha."
);
const boldedStart = extractSummaryNote(
  "**Overnight EV charging on 2026-12-20:** overnight grid import rose " +
  "because the EV charger was running."
);
const healthy = healthAnomalies({
  sensor_health: {
    missing_import_hours: 0,
    missing_price_hours: 0,
    unavailable_sensors: []
  },
  report: { data_gaps: [] }
});
const missingImport = healthAnomalies({
  sensor_health: {
    missing_import_hours: 4,
    missing_price_hours: 0,
    unavailable_sensors: []
  },
  report: { data_gaps: [] }
});
console.log(JSON.stringify({
  blocks, spanish, bolded, boldedSpanish, boldedStart, healthy, missingImport
}));
"""
    )
    completed = subprocess.run(
        [node, "-e", program],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["blocks"] == [
        {"type": "p", "text": "This report covers 7 days."},
        {"type": "list", "items": ["Keep the heater off.", "Shift laundry."]},
        {"type": "p", "text": "The net cost paid is 5.01 euros."},
        {
            "type": "note",
            "text": (
                "Overnight EV charging on 2026-12-20: overnight grid import rose "
                "because the EV charger was running."
            ),
        },
    ]
    assert payload["spanish"]["body"] == "El coste neto pagado es 5.01 euros."
    assert payload["spanish"]["note"].startswith("Carga nocturna del VE el 2026-12-20:")
    assert payload["bolded"]["body"] == "The net cost paid is 5.01 euros."
    assert payload["bolded"]["note"].startswith("**Overnight EV charging on 2026-12-20:**")
    assert "**" not in payload["bolded"]["body"]
    assert payload["boldedSpanish"]["body"] == "El coste neto pagado es 5.01 euros."
    assert payload["boldedSpanish"]["note"].startswith(
        "**Carga nocturna del VE el 2026-12-20:**"
    )
    assert payload["boldedStart"]["body"] == ""
    assert payload["boldedStart"]["note"].startswith("**Overnight EV charging on 2026-12-20:**")
    assert payload["healthy"]["any"] is False
    assert payload["missingImport"]["any"] is True
    assert payload["missingImport"]["missingImport"] == 4
    assert payload["missingImport"]["unavailable"] == []


def test_health_reports_mode_without_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HA_TOKEN", "super-secret-ha-token")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.delenv("ENERGY_ADVISOR_MODEL", raising=False)
    response = _client().get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["source"] == "demo"
    assert payload["no_llm"] is True
    assert payload["llm_configured"] is False
    assert payload["has_snapshot"] is False
    assert payload["ask_enabled"] is False
    dumped = response.text
    assert "super-secret-ha-token" not in dumped
    assert "sk-secret-openai" not in dumped
    assert "HA_TOKEN" not in dumped


def test_analyze_demo_no_llm() -> None:
    client = _client()
    response = client.post("/api/analyze", json={"no_llm": True, "language": "en"})
    assert response.status_code == 200
    payload = response.json()
    deps = AdvisorDeps(config=demo_advisor_config(), data_source=DemoDataSource(), days=7)
    metrics = deps.period_metrics()
    assert payload["mode"] == "deterministic"
    assert payload["source"] == "demo"
    assert payload["ask_enabled"] is False
    assert payload["metrics"]["total_import_kwh"] == format(metrics.total_import_kwh, "f")
    assert payload["metrics"]["total_cost_eur"] == format(metrics.total_cost_eur, "f")
    assert payload["metrics"]["solar_kwh"] is not None
    assert payload["metrics"]["self_consumption_pct"] is not None
    assert payload["findings"]
    assert payload["notes"] == [
        "Demo mode uses the built-in 7-day home. Energy Dashboard discovery did not run."
    ]
    assert payload["sensor_health"]["unavailable_sensors"]
    assert payload["report"] is None
    health = client.get("/api/health").json()
    assert health["has_snapshot"] is True
    assert health["ask_enabled"] is False


def test_analyze_demo_with_offline_function_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: _offline_report_model(),
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = _client(_demo_settings(no_llm=False, model="ollama:llama3.2"))
    response = client.post("/api/analyze", json={"language": "en"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "llm"
    assert payload["report"]["summary"]
    assert payload["report"]["recommendations"]
    assert payload["ask_enabled"] is True


def test_analyze_live_and_auto_discover_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fresh_client(cls: type[HomeAssistantClient]) -> HomeAssistantClient:
        return HomeAssistantClient(
            "http://ha.local:8123",
            "test-token",
            httpx.MockTransport(_live_handler),
        )

    monkeypatch.setattr(HomeAssistantClient, "from_env", classmethod(_fresh_client))
    live = TestClient(
        create_app(
            ServeSettings(
                demo=False,
                config_path=EXAMPLE,
                no_llm=True,
                timezone="Europe/Madrid",
                days=1,
            )
        )
    )
    live_response = live.post("/api/analyze", json={"no_llm": True})
    assert live_response.status_code == 200
    live_payload = live_response.json()
    assert live_payload["source"] == "live"
    assert live_payload["metrics"]["missing_import_hours"] == 24
    assert "test-token" not in live_response.text

    config = AdvisorConfig(
        entities=EntityMapping(grid_import="sensor.grid_import_kwh"),
        tariff=TariffConfig(
            kind="sensor",
            import_price_entity="sensor.electricity_price",
            export_compensation_eur_per_kwh=0.05,
        ),
    )
    monkeypatch.setattr(
        "energy_advisor.web.app.discover_from_env",
        lambda: DiscoveryResult(
            config=config,
            yaml_text="unused",
            warnings=("Grid import has no price entity.",),
            notes=(
                "The battery sensors on the Energy Dashboard measure energy in kWh "
                "(sensor.fsp_ne_188218898_module_1_total_discharge_energy, "
                "sensor.fsp_ne_188218898_module_1_total_charge_energy), "
                "not charge percent.",
            ),
        ),
    )
    discovered = TestClient(
        create_app(
            ServeSettings(
                demo=False,
                auto_discover=True,
                no_llm=True,
                timezone="Europe/Madrid",
                days=1,
            )
        )
    )
    auto_response = discovered.post("/api/analyze", json={"no_llm": True})
    assert auto_response.status_code == 200
    auto_payload = auto_response.json()
    assert auto_payload["source"] == "auto-discover"
    assert auto_payload["mode"] == "deterministic"
    assert auto_payload["warnings"] == ["Grid import has no price entity."]
    assert auto_payload["notes"]
    assert "sensor.fsp_ne_188218898_module_1_total_discharge_energy" in auto_payload["notes"][0]
    assert "test-token" not in auto_response.text

    monkeypatch.setattr(
        "energy_advisor.web.app.discover_from_env",
        lambda: DiscoveryResult(
            config=AdvisorConfig(
                entities=EntityMapping(
                    grid_import="sensor.grid_import_kwh",
                    battery_soc="sensor.batteries_state_of_charge",
                    ev_charger="sensor.scharger_total_energy",
                ),
                tariff=TariffConfig(
                    kind="sensor",
                    import_price_entity="sensor.electricity_price",
                    export_compensation_eur_per_kwh=0.05,
                ),
            ),
            yaml_text="unused",
            notes=(
                "Auto-detected battery charge percent sensor: sensor.batteries_state_of_charge.",
                "Auto-detected EV charger energy meter: sensor.scharger_total_energy.",
            ),
        ),
    )
    overridden = TestClient(
        create_app(
            ServeSettings(
                demo=False,
                auto_discover=True,
                no_llm=True,
                timezone="Europe/Madrid",
                days=1,
                ev_charger_entity="sensor.manual_ev_kwh",
                battery_soc_entity="sensor.manual_battery_soc",
            )
        )
    )
    override_response = overridden.post("/api/analyze", json={"no_llm": True})
    assert override_response.status_code == 200
    override_payload = override_response.json()
    override_notes = " ".join(override_payload["notes"])
    assert "Battery charge percent is taken from sensor.manual_battery_soc." in override_notes
    assert "EV charger energy meter is taken from sensor.manual_ev_kwh." in override_notes
    assert "Auto-detected battery charge percent sensor" not in override_notes
    assert "Auto-detected EV charger energy meter" not in override_notes
    assert "sensor.batteries_state_of_charge" not in override_notes
    assert "sensor.scharger_total_energy" not in override_notes


def test_ask_happy_path_reuses_cached_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    source = CountingSource()
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: _offline_report_model(),
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
        lambda *args, **kwargs: _offline_qa_model(
            "Cached import is available without another history fetch."
        ),
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = TestClient(
        create_app(
            _demo_settings(
                no_llm=False,
                model="ollama:llama3.2",
                source_factory=lambda: source,
            )
        )
    )
    analyze = client.post("/api/analyze", json={})
    assert analyze.status_code == 200
    assert source.hourly_calls == 1
    ask = client.post("/api/ask", json={"question": "How much did we import?"})
    assert ask.status_code == 200
    payload = ask.json()
    assert "Cached import" in payload["answer"]
    assert source.hourly_calls == 1
    assert source.status_calls == 1
    spanish = client.post(
        "/api/ask",
        json={"question": "How much did we import?", "language": "es"},
    )
    assert spanish.status_code == 200
    assert spanish.json()["language"] == "es"
    english = client.post("/api/ask", json={"question": "How much did we import?"})
    assert english.status_code == 200
    assert english.json()["language"] == "en"
    assert source.hourly_calls == 1


def test_ask_without_snapshot_is_an_error() -> None:
    response = _client(_demo_settings(no_llm=False, model="ollama:llama3.2")).post(
        "/api/ask",
        json={"question": "What happened overnight?"},
    )
    assert response.status_code == 400
    payload = response.json()
    assert "no analysis snapshot" in payload["error"]
    assert "Traceback" not in response.text


def test_ask_in_no_llm_mode_is_an_error() -> None:
    client = _client()
    analyze = client.post("/api/analyze", json={"no_llm": True})
    assert analyze.status_code == 200
    response = client.post("/api/ask", json={"question": "What should I do?"})
    assert response.status_code == 400
    assert "--no-llm" in response.json()["error"]
    assert "Traceback" not in response.text


def test_ingress_header_and_subpath_routing() -> None:
    client = _client()
    prefixed = client.get("/", headers={"X-Ingress-Path": "/api/hassio_ingress/abc123"})
    assert prefixed.status_code == 200
    assert 'base href="/api/hassio_ingress/abc123/"' in prefixed.text
    health = client.get(
        "/api/health",
        headers={"X-Ingress-Path": "/api/hassio_ingress/abc123"},
    )
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    analyze = client.post(
        "/api/analyze",
        json={"no_llm": True},
        headers={"X-Ingress-Path": "/api/hassio_ingress/abc123"},
    )
    assert analyze.status_code == 200
    ask = client.post(
        "/api/ask",
        json={"question": "How much did we import?"},
        headers={"X-Ingress-Path": "/api/hassio_ingress/abc123"},
    )
    assert ask.status_code == 400

    root = FastAPI()
    root.mount("/api/hassio_ingress/abc123", create_app(_demo_settings()))
    mounted = TestClient(root)
    mounted_health = mounted.get("/api/hassio_ingress/abc123/api/health")
    assert mounted_health.status_code == 200
    mounted_index = mounted.get("/api/hassio_ingress/abc123/")
    assert mounted_index.status_code == 200
    assert "./api/analyze" in mounted_index.text
    mounted_analyze = mounted.post(
        "/api/hassio_ingress/abc123/api/analyze",
        json={"no_llm": True},
    )
    assert mounted_analyze.status_code == 200
    mounted_ask = mounted.post(
        "/api/hassio_ingress/abc123/api/ask",
        json={"question": "How much did we import?"},
    )
    assert mounted_ask.status_code == 400


def test_xss_payload_is_not_executed_by_the_ui() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "innerHTML" not in html
    assert "insertAdjacentHTML" not in html
    assert "document.write" not in html
    assert "textContent" in html
    client = _client()
    sneaky = client.get("/", headers={"X-Ingress-Path": '"><script>alert(1)</script>'})
    assert sneaky.status_code == 200
    assert "<script>alert(1)</script>" not in sneaky.text
    assert safe_ingress_path('"><script>alert(1)</script>') == ""
    for payload in ("//evil.com", "/\\evil.com", "/foo?x=1", "/foo#bar"):
        assert safe_ingress_path(payload) == ""
        injected = client.get("/", headers={"X-Ingress-Path": payload})
        assert injected.status_code == 200
        assert "evil.com" not in injected.text
        assert 'base href="./"' in injected.text


def test_secret_redaction_in_error_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    token = "ha-live-token-value"
    api_key = "sk-openai-secret-value"
    supervisor = "supervisor-secret-token-value"
    monkeypatch.setenv("HA_TOKEN", token)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setenv("SUPERVISOR_TOKEN", supervisor)
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "openai:gpt-4o-mini")

    def boom(*_args: object, **_kwargs: object) -> EnergyReport:
        raise ValueError(f"provider rejected {token} and {api_key} and {supervisor}")

    monkeypatch.setattr("energy_advisor.web.app.run_analysis", boom)
    client = _client(_demo_settings(no_llm=False, model="openai:gpt-4o-mini"))
    response = client.post("/api/analyze", json={"no_llm": False})
    assert response.status_code == 400
    assert token not in response.text
    assert api_key not in response.text
    assert supervisor not in response.text
    assert "[REDACTED]" in response.text
    assert "Traceback" not in response.text


def test_analyze_error_does_not_include_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> EnergyReport:
        raise RuntimeError("secret boom\nTraceback (most recent call last):\n  File x")

    monkeypatch.setattr("energy_advisor.web.app.run_analysis", boom)
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = _client(_demo_settings(no_llm=False, model="ollama:llama3.2"))
    response = client.post("/api/analyze", json={})
    assert response.status_code == 500
    assert "Traceback" not in response.text
    assert "secret boom" not in response.text
    assert response.json()["error"] == "internal server error"


def test_serve_parser_defaults_and_overrides() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["serve", "--demo"])
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8099
    assert defaults.demo is True
    custom = parser.parse_args(
        [
            "serve",
            "--demo",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--no-llm",
            "--language",
            "es",
            "--timezone",
            "Europe/Madrid",
            "--timeout",
            "12.5",
            "--model",
            "ollama:llama3.2",
        ]
    )
    assert custom.host == "0.0.0.0"
    assert custom.port == 9000
    assert custom.no_llm is True
    assert custom.language == "es"
    assert custom.timezone == "Europe/Madrid"
    assert custom.timeout == 12.5
    assert custom.model == "ollama:llama3.2"


def test_serve_cli_starts_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_run(settings: ServeSettings, *, host: str, port: int) -> None:
        seen["host"] = host
        seen["port"] = port
        seen["demo"] = settings.demo
        seen["no_llm"] = settings.no_llm

    monkeypatch.setattr("energy_advisor.web.app.run_server", fake_run)
    code = main(["serve", "--demo", "--no-llm", "--host", "0.0.0.0", "--port", "8099"])
    assert code == 0
    assert seen == {"host": "0.0.0.0", "port": 8099, "demo": True, "no_llm": True}


def test_serve_requires_a_source(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["serve"])
    captured = capsys.readouterr()
    assert code != 0
    assert "--demo" in captured.err
    assert "Traceback" not in captured.err


def test_existing_analyze_cli_still_works(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--format", "json"])
    captured = capsys.readouterr()
    assert code == 0
    assert '"mode": "deterministic"' in captured.out


_REAL_HTTPX_CLIENT = httpx.Client


def _mock_http_client(handler):  # type: ignore[no-untyped-def]
    transport = httpx.MockTransport(handler)

    def factory(*_args: object, **_kwargs: object) -> httpx.Client:
        return _REAL_HTTPX_CLIENT(transport=transport, follow_redirects=False)

    return factory


def test_llm_status_hides_configured_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-anthropic")
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "openai:gpt-4o-mini")
    client = _client(_demo_settings(no_llm=False, model="openai:gpt-4o-mini"))
    response = client.get("/api/llm")
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "openai"
    assert payload["model"] == "gpt-4o-mini"
    assert payload["openai_key_configured"] is True
    assert payload["anthropic_key_configured"] is True
    dumped = response.text
    assert "sk-secret-openai" not in dumped
    assert "sk-secret-anthropic" not in dumped
    health = client.get("/api/health")
    assert "sk-secret-openai" not in health.text
    assert health.json()["llm"]["openai_key_configured"] is True


def test_ollama_discover_lists_models_and_normalizes_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:latest"}, {"name": "mistral"}]},
        )

    monkeypatch.setattr("energy_advisor.web.llm_setup.httpx.Client", _mock_http_client(handler))
    client = _client()
    with_v1 = client.post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://ollama.local:11434/v1"},
    )
    assert with_v1.status_code == 200
    payload = with_v1.json()
    assert payload["ok"] is True
    assert payload["models"] == ["llama3.2:latest", "mistral"]
    assert payload["base_url"] == "http://ollama.local:11434/v1"
    without_v1 = client.post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://ollama.local:11434"},
    )
    assert without_v1.status_code == 200
    assert without_v1.json()["base_url"] == "http://ollama.local:11434/v1"
    assert seen == [
        "http://ollama.local:11434/api/tags",
        "http://ollama.local:11434/api/tags",
    ]


def test_ollama_discover_unreachable_and_timeout_are_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(
        "energy_advisor.web.llm_setup.httpx.Client",
        _mock_http_client(unreachable),
    )
    client = _client()
    refused = client.post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://192.168.1.10:11434"},
    )
    assert refused.status_code == 400
    error = refused.json()["error"]
    assert "192.168.1.10:11434" in error
    assert "OLLAMA_HOST=0.0.0.0" in error
    assert "Traceback" not in refused.text

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    monkeypatch.setattr("energy_advisor.web.llm_setup.httpx.Client", _mock_http_client(timeout))
    timed = client.post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://192.168.1.10:11434/v1"},
    )
    assert timed.status_code == 400
    assert "Timed out" in timed.json()["error"]
    assert "192.168.1.10:11434" in timed.json()["error"]


def test_ollama_discover_rejects_invalid_urls() -> None:
    client = _client()
    for url in (
        "file:///etc/passwd",
        "ftp://ollama.local:11434",
        "javascript:alert(1)",
        "http://user:secret@ollama.local:11434",
        "not-a-url",
        "http://",
    ):
        response = client.post("/api/llm/ollama/discover", json={"base_url": url})
        assert response.status_code == 400
        assert "http://" in response.json()["error"] or "Ollama URL" in response.json()["error"]
        assert "secret" not in response.text
        assert "Traceback" not in response.text
    invalid_port = client.post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://ollama.local:99999"},
    )
    assert invalid_port.status_code == 400
    assert invalid_port.json()["code"] == "url_invalid_port"
    assert "invalid port" in invalid_port.json()["error"]
    assert "Port out of range" not in invalid_port.text


def test_openai_and_anthropic_connection_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_key = "sk-openai-live-secret"
    anthropic_key = "sk-anthropic-live-secret"
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization") or request.headers.get("x-api-key") or ""
        seen.append((str(request.url), auth))
        if "openai.com" in str(request.url):
            if openai_key not in auth and "env-openai-key" not in auth:
                return httpx.Response(401, json={"error": {"message": f"bad {openai_key}"}})
            return httpx.Response(200, json={"data": []})
        if anthropic_key not in auth and "env-anthropic-key" not in auth:
            return httpx.Response(401, json={"error": {"message": f"bad {anthropic_key}"}})
        return httpx.Response(200, json={"data": []})

    monkeypatch.setattr("energy_advisor.web.llm_setup.httpx.Client", _mock_http_client(handler))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = _client()

    openai_ok = client.post(
        "/api/llm/test",
        json={"provider": "openai", "api_key": openai_key, "model": "gpt-4o-mini"},
    )
    assert openai_ok.status_code == 200
    assert openai_ok.json()["ok"] is True
    assert openai_key not in openai_ok.text

    anthropic_ok = client.post(
        "/api/llm/test",
        json={"provider": "anthropic", "api_key": anthropic_key},
    )
    assert anthropic_ok.status_code == 200
    assert anthropic_key not in anthropic_ok.text

    openai_bad = client.post(
        "/api/llm/test",
        json={"provider": "openai", "api_key": "wrong-openai-key"},
    )
    assert openai_bad.status_code == 400
    assert "rejected the API key" in openai_bad.json()["error"]
    assert "wrong-openai-key" not in openai_bad.text
    assert openai_key not in openai_bad.text

    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-anthropic-key")
    env_openai = client.post("/api/llm/test", json={"provider": "openai"})
    env_anthropic = client.post("/api/llm/test", json={"provider": "anthropic"})
    assert env_openai.status_code == 200
    assert env_anthropic.status_code == 200
    assert "env-openai-key" not in env_openai.text
    assert "env-anthropic-key" not in env_anthropic.text
    assert any("env-openai-key" in auth for _url, auth in seen)
    assert any("env-anthropic-key" in auth for _url, auth in seen)


def test_cloud_test_requires_a_key_without_echoing_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = _client().post("/api/llm/test", json={"provider": "openai"})
    assert response.status_code == 400
    assert "API key" in response.json()["error"]
    assert "Traceback" not in response.text


def test_apply_runtime_llm_config_switches_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: _offline_report_model(),
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ENERGY_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    client = _client(_demo_settings(no_llm=True))

    deterministic = client.post("/api/analyze", json={"no_llm": True})
    assert deterministic.status_code == 200
    assert deterministic.json()["mode"] == "deterministic"

    applied_ollama = client.post(
        "/api/llm/apply",
        json={
            "provider": "ollama",
            "model": "llama3.2",
            "ollama_base_url": "http://ollama.local:11434",
        },
    )
    assert applied_ollama.status_code == 200
    ollama_status = applied_ollama.json()
    assert ollama_status["no_llm"] is False
    assert ollama_status["model_spec"] == "ollama:llama3.2"
    assert ollama_status["ollama_base_url"] == "http://ollama.local:11434/v1"
    assert ollama_status["session_applied"] is True
    health = client.get("/api/health").json()
    assert health["no_llm"] is False
    assert health["llm_configured"] is True

    llm_run = client.post("/api/analyze", json={"no_llm": False, "language": "en"})
    assert llm_run.status_code == 200
    assert llm_run.json()["mode"] == "llm"
    assert llm_run.json()["ask_enabled"] is True

    applied_none = client.post("/api/llm/apply", json={"provider": "none"})
    assert applied_none.status_code == 200
    assert applied_none.json()["no_llm"] is True
    health_after_none = client.get("/api/health").json()
    assert health_after_none["ask_enabled"] is False
    blocked = client.post("/api/ask", json={"question": "What happened overnight?"})
    assert blocked.status_code == 400
    assert "--no-llm" in blocked.json()["error"]
    deterministic_again = client.post("/api/analyze", json={"no_llm": True})
    assert deterministic_again.status_code == 200
    assert deterministic_again.json()["mode"] == "deterministic"
    ask = client.post("/api/ask", json={"question": "What happened overnight?"})
    assert ask.status_code == 400
    assert "--no-llm" in ask.json()["error"]


def test_apply_openai_uses_env_key_and_never_returns_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-openai-apply-secret"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    client = _client(_demo_settings(no_llm=True))
    applied = client.post(
        "/api/llm/apply",
        json={"provider": "openai", "model": "gpt-4o-mini"},
    )
    assert applied.status_code == 200
    payload = applied.json()
    assert payload["provider"] == "openai"
    assert payload["model_spec"] == "openai:gpt-4o-mini"
    assert payload["openai_key_configured"] is True
    assert secret not in applied.text

    pasted = "sk-pasted-openai-secret"
    pasted_apply = client.post(
        "/api/llm/apply",
        json={"provider": "openai", "model": "gpt-4o", "api_key": pasted},
    )
    assert pasted_apply.status_code == 200
    assert pasted not in pasted_apply.text
    assert secret not in pasted_apply.text
    status = client.get("/api/llm")
    assert pasted not in status.text
    assert secret not in status.text
    assert os.environ.get("OPENAI_API_KEY") == secret


def test_ollama_discover_rejects_oversized_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, content=b"{" + (b"a" * 1_000_001) + b"}")

    monkeypatch.setattr("energy_advisor.web.llm_setup.httpx.Client", _mock_http_client(handler))
    response = _client().post(
        "/api/llm/ollama/discover",
        json={"base_url": "http://ollama.local:11434"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == "response_too_large"


def test_apply_llm_after_deterministic_enables_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
        lambda *args, **kwargs: _offline_qa_model(
            "Cached snapshot is enough to answer."
        ),
    )
    client = _client(_demo_settings(no_llm=True))
    analyze = client.post("/api/analyze", json={"no_llm": True})
    assert analyze.status_code == 200
    assert client.get("/api/health").json()["ask_enabled"] is False
    applied = client.post(
        "/api/llm/apply",
        json={"provider": "ollama", "model": "llama3.2"},
    )
    assert applied.status_code == 200
    assert client.get("/api/health").json()["ask_enabled"] is True
    ask = client.post("/api/ask", json={"question": "How much did we import?"})
    assert ask.status_code == 200
    assert "Cached snapshot" in ask.json()["answer"]


def test_applied_openai_key_is_not_reused_for_anthropic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openai_key = "sk-openai-session-secret"
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization") or request.headers.get("x-api-key") or ""
        seen.append(auth)
        return httpx.Response(401, json={"error": {"message": "nope"}})

    monkeypatch.setattr("energy_advisor.web.llm_setup.httpx.Client", _mock_http_client(handler))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = _client(_demo_settings(no_llm=True))
    applied = client.post(
        "/api/llm/apply",
        json={"provider": "openai", "model": "gpt-4o-mini", "api_key": openai_key},
    )
    assert applied.status_code == 200
    assert openai_key not in applied.text
    anthropic = client.post("/api/llm/test", json={"provider": "anthropic"})
    assert anthropic.status_code == 400
    assert anthropic.json()["code"] == "cloud_key_required"
    assert openai_key not in anthropic.text
    assert seen == []
    status = client.get("/api/llm").json()
    assert status["openai_key_configured"] is True
    assert status["anthropic_key_configured"] is False


def test_ui_keeps_tested_key_until_apply_or_provider_change() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    test_fn = html.split("async function testCloud()")[1].split("async function applySetup()")[0]
    assert 'els.apiKey.value = ""' not in test_fn
    apply_fn = html.split("async function applySetup()")[1].split("async function runAnalysis()")[0]
    assert 'els.apiKey.value = ""' in apply_fn
    change = html.split('els.provider.addEventListener("change"')[1].split(
        "els.ollamaTest.addEventListener"
    )[0]
    assert 'els.apiKey.value = ""' in change
    assert 'els.cloudCustom.value = ""' in change
    assert 'llm.provider === "ollama" && llm.model' in html


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            payload = json.loads("\n".join(data_lines))
            assert isinstance(payload, dict)
            events.append((event_name, payload))
    return events


def _llm_ask_client(monkeypatch: pytest.MonkeyPatch, answer: str) -> TestClient:
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: _offline_report_model(),
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
        lambda *args, **kwargs: _offline_qa_model(answer),
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = _client(_demo_settings(no_llm=False, model="ollama:llama3.2"))
    analyze = client.post("/api/analyze", json={"language": "en"})
    assert analyze.status_code == 200
    return client


def test_ask_stream_emits_stages_then_guarded_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _llm_ask_client(
        monkeypatch,
        "Cached import is 12.345 euros according to the snapshot.",
    )
    response = client.post(
        "/api/ask/stream",
        json={"question": "How much did we import?", "language": "en"},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = _parse_sse(response.text)
    names = [name for name, _payload in events]
    assert names[:3] == ["stage", "stage", "stage"]
    assert names[-1] == "done"
    stages = [payload["stage"] for name, payload in events if name == "stage"]
    assert stages == ["preparing_snapshot", "querying_model", "verifying_answer"]
    assert events[0][1]["label"] == "Loading 7-day snapshot & hourly breakdown…"
    assert "Thinking with ollama:llama3.2" in str(events[1][1]["label"])
    done = events[-1][1]
    assert "12.35 euros" in str(done["answer"])
    assert "12.345" not in str(done["answer"])
    assert done["language"] == "en"
    assert isinstance(done["elapsed_seconds"], (int, float))
    classic = client.post("/api/ask", json={"question": "How much did we import?"})
    assert classic.status_code == 200
    assert "12.35 euros" in classic.json()["answer"]


def test_ask_stream_spanish_stage_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _llm_ask_client(monkeypatch, "La importación en caché está disponible.")
    response = client.post(
        "/api/ask/stream",
        json={"question": "¿Cuánto importamos?", "language": "es"},
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    labels = [str(payload["label"]) for name, payload in events if name == "stage"]
    assert labels[0].startswith("Cargando la instantánea")
    assert labels[1].startswith("Pensando con ollama:llama3.2")
    assert labels[2].startswith("Comprobando cifras")
    assert events[-1][0] == "done"
    assert events[-1][1]["language"] == "es"


def test_ask_stream_keeps_polarity_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _llm_ask_client(
        monkeypatch,
        "This resulted in a savings of 2.3721 euros.",
    )
    response = client.post(
        "/api/ask/stream",
        json={"question": "What happened overnight?"},
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert events[-1][0] == "done"
    answer = str(events[-1][1]["answer"])
    assert "savings of 2.37" not in answer
    assert "net cost paid" in answer


def test_ask_stream_without_snapshot_emits_error() -> None:
    response = _client(_demo_settings(no_llm=False, model="ollama:llama3.2")).post(
        "/api/ask/stream",
        json={"question": "What happened overnight?"},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    events = _parse_sse(response.text)
    assert events == [
        (
            "error",
            {"error": "no analysis snapshot: run analysis before asking a question"},
        )
    ]
    classic = _client(_demo_settings(no_llm=False, model="ollama:llama3.2")).post(
        "/api/ask",
        json={"question": "What happened overnight?"},
    )
    assert classic.status_code == 400
    assert "no analysis snapshot" in classic.json()["error"]


def test_ask_stream_in_no_llm_mode_emits_error() -> None:
    client = _client()
    analyze = client.post("/api/analyze", json={"no_llm": True})
    assert analyze.status_code == 200
    response = client.post("/api/ask/stream", json={"question": "What should I do?"})
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert events[0][0] == "error"
    assert "--no-llm" in str(events[0][1]["error"])
    classic = client.post("/api/ask", json={"question": "What should I do?"})
    assert classic.status_code == 400
    assert "--no-llm" in classic.json()["error"]


def test_ask_stream_error_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    token = "ha-live-token-value"
    api_key = "sk-openai-secret-value"
    monkeypatch.setenv("HA_TOKEN", token)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    client = _llm_ask_client(monkeypatch, "Cached import is available.")

    async def boom(*_args: object, **_kwargs: object) -> str:
        raise ValueError(f"provider rejected {token} and {api_key}")

    monkeypatch.setattr("energy_advisor.web.app.run_followup", boom)
    response = client.post("/api/ask/stream", json={"question": "How much did we import?"})
    assert response.status_code == 200
    assert token not in response.text
    assert api_key not in response.text
    assert "[REDACTED]" in response.text
    assert "Traceback" not in response.text
    events = _parse_sse(response.text)
    assert events[-1][0] == "error"
    classic = client.post("/api/ask", json={"question": "How much did we import?"})
    assert classic.status_code == 400
    assert token not in classic.text
    assert api_key not in classic.text


def test_ask_stream_ingress_header_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _llm_ask_client(monkeypatch, "Cached import is available.")
    response = client.post(
        "/api/ask/stream",
        json={"question": "How much did we import?"},
        headers={"X-Ingress-Path": "/api/hassio_ingress/abc123"},
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [name for name, _payload in events][-1] == "done"


def test_ask_stream_cancels_in_flight_followup_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    cancelled = threading.Event()
    finished = threading.Event()

    async def slow_followup(*_args: object, **_kwargs: object) -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finished.set()
        return "late answer"

    client = _llm_ask_client(monkeypatch, "unused")
    monkeypatch.setattr("energy_advisor.web.app.run_followup", slow_followup)

    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"question": "How much did we import?"},
    ) as response:
        assert response.status_code == 200
        assert started.wait(2)

    assert cancelled.wait(2)
    assert not finished.is_set()


def _analyze(client: TestClient, **body: object) -> dict:
    response = client.post("/api/analyze", json={"no_llm": True, **body})
    assert response.status_code == 200
    return response.json()


def _config_settings(**overrides: object) -> ServeSettings:
    return ServeSettings(
        config_path=EXAMPLE,
        no_llm=True,
        source_factory=DemoDataSource,
        **overrides,  # type: ignore[arg-type]
    )


def test_demo_proposals_show_both_kinds_without_decoys() -> None:
    response = _client().post("/api/analyze", json={"no_llm": True})
    assert response.status_code == 200
    for decoy in ("exemplar", "0.123456", "-0.654321"):
        assert decoy not in response.text.lower()
    payload = response.json()
    proposals = payload["proposals"]
    assert {item["kind"] for item in proposals} == {"manual", "automation"}
    assert {item["source"] for item in proposals} == {"finding", "inventory"}
    for item in proposals:
        assert "note" not in item["evidence"]
        if item["kind"] == "automation":
            assert "climate.set_temperature" in item["yaml"]
        else:
            assert item["yaml"] is None

    impacts = {
        finding["code"]: float(finding["estimated_impact_eur"])
        for finding in payload["findings"]
        if finding["estimated_impact_eur"] is not None
    }
    priced = [item for item in proposals if item["impact_eur"] is not None]
    assert priced
    for item in priced:
        assert item["impact_eur"] == pytest.approx(impacts[item["code"]])
        assert item["impact_kind"] in ("extra_cost", "potential_savings")


def test_inventory_summary_has_status_and_counts_only() -> None:
    payload = _analyze(_client())
    expected = demo_home_inventory()
    assert payload["inventory"] == {
        "status": "scanned",
        "counted": len(expected.entities),
        "by_capability": expected.counts(),
    }
    dumped = json.dumps(payload["inventory"])
    for entity in expected.entities:
        assert entity.entity_id not in dumped
    assert payload["notes"] == [
        "Demo mode uses the built-in 7-day home. Energy Dashboard discovery did not run."
    ]
    assert payload["warnings"] == []


def test_spanish_analysis_gives_spanish_proposals() -> None:
    client = _client()
    english = _analyze(client, language="en")["proposals"]
    spanish = _analyze(client, language="es")["proposals"]
    assert [item["id"] for item in english] == [item["id"] for item in spanish]
    for one, other in zip(english, spanish, strict=True):
        assert one["title"] != other["title"]


@pytest.mark.parametrize(
    ("scan_result", "status"),
    [(demo_home_inventory(), "scanned"), (None, "unavailable")],
)
def test_config_mode_scans_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, scan_result: object, status: str
) -> None:
    threads: list[threading.Thread] = []

    def scan() -> object:
        threads.append(threading.current_thread())
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return scan_result

    monkeypatch.setattr("energy_advisor.web.app.scan_home_inventory_from_env", scan)
    # A home without climates: nothing to warn about.
    monkeypatch.setattr(
        "energy_advisor.web.app.scan_climate_inventory_from_env", HomeInventory
    )
    payload = _analyze(TestClient(create_app(_config_settings())))
    assert len(threads) == 1
    assert payload["inventory"]["status"] == status
    assert payload["warnings"] == []
    assert payload["notes"] == []


def test_config_mode_without_credentials_reports_unavailable() -> None:
    payload = _analyze(TestClient(create_app(_config_settings())))
    assert payload["inventory"] == {"status": "unavailable", "counted": 0, "by_capability": {}}


@pytest.mark.parametrize("scanned", [True, False])
def test_auto_discover_reuses_the_discovery_inventory(
    monkeypatch: pytest.MonkeyPatch, scanned: bool
) -> None:
    calls: list[str] = []

    def discover() -> DiscoveryResult:
        calls.append("discover")
        return DiscoveryResult(
            config=demo_advisor_config(),
            inventory=demo_home_inventory() if scanned else None,
        )

    def scan() -> None:
        raise AssertionError("auto-discover must not scan twice")

    monkeypatch.setattr("energy_advisor.web.app.discover_from_env", discover)
    monkeypatch.setattr("energy_advisor.web.app.scan_home_inventory_from_env", scan)
    client = TestClient(
        create_app(ServeSettings(auto_discover=True, no_llm=True, source_factory=DemoDataSource))
    )
    payload = _analyze(client)
    assert calls == ["discover"]
    assert payload["inventory"]["status"] == ("scanned" if scanned else "unavailable")
    sources = {item["source"] for item in payload["proposals"]}
    assert sources == ({"finding", "inventory"} if scanned else {"finding"})


def test_failed_scan_keeps_the_report_and_finding_proposals(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def scan() -> None:
        raise RuntimeError("raw-state-data")

    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: _offline_report_model(),
    )
    client = _client(
        _demo_settings(no_llm=False, model="ollama:llama3.2", inventory_factory=scan)
    )
    with caplog.at_level(logging.WARNING):
        response = client.post("/api/analyze", json={})
    assert response.status_code == 200
    payload = response.json()
    assert payload["report"]["summary"]
    assert payload["inventory"]["status"] == "unavailable"
    assert payload["proposals"]
    assert {item["source"] for item in payload["proposals"]} == {"finding"}
    assert "RuntimeError" in caplog.text
    assert "raw-state-data" not in caplog.text + response.text


def test_proposal_failure_keeps_the_report(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("raw-state-data")

    monkeypatch.setattr("energy_advisor.web.app.build_proposals", boom)
    with caplog.at_level(logging.WARNING):
        payload = _analyze(_client())
    assert payload["proposals"] == []
    assert payload["inventory"]["status"] == "scanned"
    assert payload["findings"]
    assert "RuntimeError" in caplog.text
    assert "raw-state-data" not in caplog.text


def test_analysis_error_does_not_wait_for_or_report_the_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    closed: list[bool] = []

    class ClosingSource(DemoDataSource):
        def fetch_hourly_points(self, start, end, entities):  # type: ignore[no-untyped-def]
            raise ValueError("history unavailable")

        def close(self) -> None:
            closed.append(True)
            release.set()

    finished = threading.Event()
    released_by_close: list[bool] = []

    def scan() -> None:
        # A request that waited for the scan before closing would time out here.
        released_by_close.append(release.wait(timeout=10))
        finished.set()

    client = _client(_demo_settings(source_factory=ClosingSource, inventory_factory=scan))
    response = client.post("/api/analyze", json={})
    assert response.status_code == 400
    assert response.json()["error"] == "history unavailable"
    assert closed == [True]
    assert finished.wait(timeout=15)
    assert released_by_close == [True]


def test_ui_still_uses_no_inner_html() -> None:
    app = create_app(_demo_settings())
    assert _peer_client(app, "127.0.0.1").get("/api/proposals").status_code == 404
    html = INDEX_HTML.read_text(encoding="utf-8")
    for word in ("innerhtml", "outerhtml", "insertadjacenthtml", "document.write"):
        assert word not in html.lower()
    # Ids are encoded, and URLs stay relative so that Ingress keeps working.
    assert '"./api/proposals/" + encodeURIComponent(id) + "/" + action' in html
    assert 'fetch("/' not in html


def test_proposals_ui_strings_exist_in_both_languages() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    english = html.split("const I18N = {")[1].split("\n      es: {")[0]
    spanish = html.split("\n      es: {")[1].split("const state")[0]
    for key in (
        "proposals",
        "proposalsHelp",
        "proposalsEmpty",
        "scanUnavailable",
        "kindManual",
        "kindAutomation",
        "impactExtraCost",
        "impactSavings",
        "yamlLabel",
    ):
        assert f"\n        {key}: " in english
        assert f"\n        {key}: " in spanish
    assert html.index('id="recs-panel"') < html.index('id="proposals-panel"')
    assert "Nothing is written to Home Assistant unless you approve" in english
    assert "not both" in english


def test_proposal_cards_render_and_hide_finding_duplicates() -> None:
    finding = {
        "id": "f", "kind": "manual", "source": "finding", "title": "F", "summary": "s",
        "steps": ["a"], "impact_eur": 1.5, "impact_kind": "extra_cost", "yaml": None,
    }
    inventory = {
        "id": "i", "kind": "automation", "source": "inventory", "title": "<img>",
        "summary": "s", "steps": [], "impact_eur": None, "impact_kind": None, "yaml": "- alias: x",
    }
    base = {"proposals": [finding, inventory], "inventory": {"status": "scanned"}}
    result = _run_ui(
        f"""
function render(payload) {{
  renderProposals(payload);
  return {{
    hidden: els.proposalsPanel.classList.contains("hidden"),
    nodes: els.proposals.children.map(dump)
  }};
}}
const base = {json.dumps(base)};
return {{
  noReport: render(Object.assign({{ report: null }}, base)),
  noRecs: render(Object.assign({{ report: {{ recommendations: [] }} }}, base)),
  recs: render(Object.assign({{ report: {{ recommendations: [{{}}] }} }}, base)),
  unavailable: render({{ proposals: [], inventory: {{ status: "unavailable" }} }}),
  missing: render({{}})
}};
"""
    )

    def titles(view: dict) -> list[str]:
        return [card["children"][0]["children"][0]["text"] for card in view["nodes"]]

    assert titles(result["noReport"]) == ["F", "<img>"]
    assert titles(result["noRecs"]) == ["F", "<img>"]
    assert titles(result["recs"]) == ["<img>"]
    manual, automation = result["noReport"]["nodes"]
    assert manual["children"][0]["children"][1]["text"] == "Manual"
    assert manual["children"][-1]["text"] == "Extra cost: 1.50 EUR"
    assert automation["children"][0]["children"][1]["text"] == "Automation"
    details = automation["children"][2]
    assert details["tag"] == "details"
    assert details["open"] is False
    assert details["children"][1]["text"] == "- alias: x"
    assert _buttons(automation) == ["Copy YAML"]
    assert [node["text"] for node in result["unavailable"]["nodes"]] == [
        "The home scan was unavailable, so no device-based proposals could be prepared.",
        "No additional proposals.",
    ]
    assert result["missing"] == {"hidden": True, "nodes": []}


# Enough of a browser to run the whole page script. ``server`` answers ``fetch``.
_FAKE_BROWSER = """
function makeNode(tag) {
  const classes = new Set();
  return {
    tag: tag, textContent: "", value: "", children: [], listeners: {}, open: false,
    disabled: false,
    get className() { return Array.from(classes).join(" "); },
    set className(value) {
      classes.clear();
      String(value).split(" ").filter(Boolean).forEach(function (name) { classes.add(name); });
    },
    classList: {
      add(name) { classes.add(name); },
      remove(name) { classes.delete(name); },
      contains(name) { return classes.has(name); },
      toggle(name, on) { if (on) classes.add(name); else classes.delete(name); }
    },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) { this.children.splice(this.children.indexOf(child), 1); },
    get firstChild() { return this.children[0]; },
    addEventListener(name, listener) { this.listeners[name] = listener; },
    setAttribute() {},
    querySelectorAll() { return []; },
    select() {}
  };
}
const nodes = {};
const document = {
  documentElement: {},
  body: makeNode("body"),
  createElement: makeNode,
  createTextNode(value) { const node = makeNode("#text"); node.textContent = value; return node; },
  createRange() { return { selectNodeContents(node) { this.node = node; } }; },
  execCommand() { return false; },
  getElementById(id) {
    if (!nodes[id]) {
      nodes[id] = makeNode(id);
      nodes[id].options = [{}, {}, {}, {}];
    }
    return nodes[id];
  }
};
const selected = [];
const confirms = [];
const window = {
  confirm(message) { confirms.push(message); return true; },
  getSelection() {
    return { removeAllRanges() {}, addRange(range) { selected.push(range.node.textContent); } };
  }
};
const requests = [];
const server = { history: { status: "ok", managed: [], events: [] }, actions: [] };
async function fetch(url, options) {
  requests.push({ url: url, body: options && options.body ? JSON.parse(options.body) : null });
  let answer = { status: 200, body: {} };
  if (url === "./api/proposals/history") answer.body = server.history;
  else if (url.indexOf("./api/proposals/") === 0) answer = server.actions.shift();
  return {
    status: answer.status,
    ok: answer.status < 400,
    headers: { get() { return "application/json"; } },
    async json() { return answer.body; }
  };
}
function settle() { return new Promise(function (resolve) { setTimeout(resolve, 0); }); }
function dump(node) {
  return {
    tag: node.tag, text: node.textContent, open: node.open === true,
    cls: node.className, disabled: node.disabled === true, children: node.children.map(dump)
  };
}
function find(node, text) {
  if (node.tag === "button" && node.textContent === text) return node;
  for (const child of node.children) {
    const found = find(child, text);
    if (found) return found;
  }
  return null;
}
async function click(node, text) {
  find(node, text).listeners.click();
  for (let turn = 0; turn < 5; turn += 1) await settle();
}
"""


def _run_ui(scenario: str) -> Any:
    """Run the page script in Node, then ``scenario``, and return what it returns."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute the Ingress UI")
    script = INDEX_HTML.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]
    program = (
        _FAKE_BROWSER
        + script
        + "\n(async function () {\nawait settle();\n"
        + scenario
        + "\n})().then(function (result) { console.log(JSON.stringify(result)); });\n"
    )
    completed = subprocess.run(
        [node], input=program, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return json.loads(completed.stdout)


def _buttons(tree: dict) -> list[str]:
    own = [tree["text"]] if tree["tag"] == "button" else []
    return own + [name for child in tree["children"] for name in _buttons(child)]


def _texts(tree: dict) -> str:
    return "\n".join([tree["text"], *(_texts(child) for child in tree["children"])])


_DIGEST = "a" * 64


def _ui_item(approval: dict | None, **extra: object) -> dict:
    lower = {"action": "climate.set_temperature", "entity_id": "climate.x", "temperature": 20.0}
    return {
        "id": "night:climate.x/1",
        "kind": "automation",
        "source": "inventory",
        "title": "Night setback",
        "summary": "s",
        "yaml": "- alias: x",
        "approval": approval,
        "automations": [
            {"alias": "Lower", "triggers": [{"at": "23:00:00"}], "actions": [lower]},
            {
                "alias": "Restore",
                "triggers": [{"at": "06:30:00"}],
                "actions": [{**lower, "temperature": 21.0}],
            },
        ],
        **extra,
    }


def _approval_for(state: str, actions: list[str], version: int = 1) -> dict:
    return {"digest": _DIGEST, "version": version, "state": state, "actions": actions}


def _card_scenario(item: dict, rest: str) -> str:
    return f"""
state.snapshot = {{ proposals: [{json.dumps(item)}] }};
renderActions();
const card = function () {{ return els.proposals.children[0]; }};
{rest}
"""


@pytest.mark.parametrize("state", get_args(ProposalState))
def test_card_buttons_follow_actions(state: ProposalState) -> None:
    actions = list(allowed_actions(state))
    item = _ui_item(_approval_for(state, actions))
    result = _run_ui(_card_scenario(item, "return dump(card());"))
    assert _buttons(result) == [name.capitalize() for name in actions] + ["Copy YAML"]


def test_card_without_approval_offers_only_copy_and_shows_reasons() -> None:
    item = _ui_item(
        None,
        policy={"reasons": [{"code": "entity_protected", "subject": "climate.x"}]},
        constraints={
            "results": [
                {"status": "pass", "code": "ok", "entity_id": "climate.x"},
                {
                    "status": "warn",
                    "code": "related_automations",
                    "entity_id": "climate.x",
                    "related": ["automation.old"],
                    "related_total": 2,
                },
            ]
        },
    )
    result = _run_ui(_card_scenario(item, "return dump(card());"))
    assert _buttons(result) == ["Copy YAML"]
    assert "Protected entity: climate.x" in _texts(result)
    assert "climate.x (2): automation.old" in _texts(result)


def test_approve_confirms_both_setpoints_and_disables_buttons_while_running() -> None:
    item = _ui_item(_approval_for("pending", ["approve", "reject"]))
    result = _run_ui(
        _card_scenario(
            item,
            """
server.actions.push({ status: 200, body: { code: "applied", version: 3, enabled: true } });
find(card(), "Approve").listeners.click();
const during = dump(card());
for (let turn = 0; turn < 5; turn += 1) await settle();
const posts = requests.filter(function (r) { return r.url.indexOf("/approve") > 0; });
return { confirms: confirms, posts: posts, during: during, after: dump(card()) };
""",
        )
    )
    (message,) = result["confirms"]
    assert "automations.yaml" in message and "comments" in message
    assert "20 °C" in message and "21 °C" in message
    assert "restore temperature (21 °C) is your normal daytime value" in message
    assert result["posts"] == [
        {
            "url": "./api/proposals/night%3Aclimate.x%2F1/approve",
            "body": {"expected_version": 1, "digest": _DIGEST},
        }
    ]
    assert all(node["disabled"] for node in _nodes(result["during"], "Approve", "Reject"))
    assert not any(node["disabled"] for node in _nodes(result["during"], "Copy YAML"))
    assert "were created" in _texts(result["after"])


def _nodes(tree: dict, *names: str) -> list[dict]:
    own = [tree] if tree["tag"] == "button" and tree["text"] in names else []
    return own + [node for child in tree["children"] for node in _nodes(child, *names)]


@pytest.mark.parametrize(
    ("status", "code", "expected", "highlight", "remove_version"),
    [
        (409, "stale_version", "Run a new analysis", False, None),
        (409, "automation_exists", "already exist", False, 1),
        (502, "apply_failed", "cleaned up", True, None),
        (502, "loaded_disabled", "loaded turned off", True, None),
        (502, "rollback_failed", "Use Remove before pasting", True, None),
        (502, "ha_unavailable", "Nothing was created", True, None),
        (503, "outcome_not_logged", "Automations may be running", False, 2),
        (502, "rollback_unavailable", "Nothing was created", True, None),
        (503, "log_broken", "integrity check", False, None),
    ],
)
def test_approve_failures_are_explained(
    status: int, code: str, expected: str, highlight: bool, remove_version: int | None
) -> None:
    item = _ui_item(_approval_for("pending", ["approve", "reject"]))
    answer = {"status": status, "body": {"code": code, "version": 2}}
    if highlight:
        answer["body"]["copy_yaml"] = True
    result = _run_ui(
        _card_scenario(
            item,
            f"""
server.actions.push({json.dumps(answer)});
await click(card(), "Approve");
const after = dump(card());
let sent = null;
if (find(card(), "Remove")) {{
  server.actions.push({{ status: 200, body: {{ code: "removed", version: 3 }} }});
  await click(card(), "Remove");
  sent = requests.filter(function (r) {{ return r.url.indexOf("/remove") > 0; }})[0].body;
}}
return {{ after: after, sent: sent }};
""",
        )
    )
    assert expected in _texts(result["after"])
    (copy,) = _nodes(result["after"], "Copy YAML")
    assert ("highlight" in copy["cls"]) is highlight
    assert result["sent"] == (
        None if remove_version is None else {"expected_version": remove_version}
    )


@pytest.mark.parametrize(
    ("action", "code", "status", "expected"),
    [
        ("disable", "disabled", 200, "not restored"),
        ("remove", "removed", 200, "not restored"),
        ("remove", "outcome_not_logged", 200, "could not record it"),
        ("disable", "automation_not_found", 409, "none of these automations"),
        ("remove", "remove_failed", 502, "may still be running"),
    ],
)
def test_rollback_answers_are_explained(
    action: str, code: str, status: int, expected: str
) -> None:
    entry = {
        "proposal_id": "p", "state": "applied", "version": 4, "actions": ["disable", "remove"]
    }
    history = {"status": "ok", "managed": [entry], "events": []}
    answer = {"status": status, "body": {"code": code, "version": 5}}
    result = _run_ui(
        f"""
server.history = {json.dumps(history)};
await loadHistory();
server.actions.push({json.dumps(answer)});
await click(els.managed, "{action.capitalize()}");
return dump(els.actionStatus);
"""
    )
    assert expected in _texts(result)
    assert _buttons(result) == (["Remove"] if code == "automation_not_found" else [])


def test_managed_list_renders_without_a_snapshot() -> None:
    history = {
        "status": "chain_broken",
        "managed": [
            {"proposal_id": "p", "state": "interrupted", "version": 2, "actions": ["remove"]}
        ],
        "events": [
            {"time": "t1", "type": "proposal_approved", "proposal_id": "p", "hash": "abc"}
        ],
    }
    result = _run_ui(
        f"""
server.history = {json.dumps(history)};
await loadHistory();
return {{
  snapshot: state.snapshot,
  loaded: requests.map(function (r) {{ return r.url; }}),
  hidden: els.managedPanel.classList.contains("hidden"),
  managed: dump(els.managed),
  history: dump(els.history)
}};
"""
    )
    assert result["snapshot"] is None
    assert "./api/proposals/history" in result["loaded"]  # at page start
    assert result["hidden"] is False
    assert _buttons(result["managed"]) == ["Remove"]
    assert "Interrupted" in _texts(result["managed"])
    assert "integrity check" in _texts(result["history"])
    assert "Proposal approved" in _texts(result["history"])


def test_broken_log_card_takes_its_buttons_from_the_managed_list() -> None:
    entry = {
        "proposal_id": "night:climate.x/1",
        "state": "applied",
        "version": 4,
        "actions": ["disable", "remove"],
    }
    history = {"status": "chain_broken", "managed": [entry], "events": []}
    result = _run_ui(
        f"server.history = {json.dumps(history)};\nawait loadHistory();\n"
        + _card_scenario(_ui_item(None), "return dump(card());")
    )
    assert _buttons(result) == ["Disable", "Remove", "Copy YAML"]


@pytest.mark.parametrize(("applied", "noted"), [(_DIGEST[:12], False), ("b" * 12, True)])
def test_a_differing_applied_digest_is_noted(applied: str, noted: bool) -> None:
    item = _ui_item(_approval_for("applied", ["disable", "remove"], version=3))
    entry = {
        "proposal_id": item["id"], "state": "applied", "version": 3,
        "actions": ["disable", "remove"], "hash": applied,
    }
    history = {"status": "ok", "managed": [entry], "events": []}
    result = _run_ui(
        f"server.history = {json.dumps(history)};\nawait loadHistory();\n"
        + _card_scenario(item, "return dump(card());")
    )
    assert ("differs from this proposal" in _texts(result)) is noted
    # The restore value, not the lowered one, is the one to check.
    assert ("restore temperature (21 °C)" in _texts(result)) is noted


@pytest.mark.parametrize("state", ["pending", "applied", "disabled"])
def test_related_warning_allows_for_own_automations(state: str) -> None:
    related = {
        "status": "warn", "code": "related_automations", "entity_id": "climate.x",
        "related": ["automation.lower"], "related_total": 1,
    }
    item = _ui_item(_approval_for(state, []), constraints={"results": [related]})
    text = _texts(_run_ui(_card_scenario(item, "return dump(card());")))
    assert ("may include this proposal's own" in text) is (state != "pending")
    assert ("Other automations" in text) is (state == "pending")


def test_failed_history_load_shows_in_the_managed_panel() -> None:
    result = _run_ui(
        """
fetch = async function () { throw new Error("offline"); };
await loadHistory();
return {
  hidden: els.managedPanel.classList.contains("hidden"),
  managed: dump(els.managed)
};
"""
    )
    assert result["hidden"] is False
    assert "history could not be loaded" in _texts(result["managed"])
    assert "Nothing is managed" not in _texts(result["managed"])


def test_unavailable_log_is_not_shown_as_nothing_managed() -> None:
    result = _run_ui(
        """
fetch = async function () {
  return {
    ok: true,
    status: 200,
    headers: { get: function () { return "application/json"; } },
    json: async function () { return { status: "unavailable", managed: [], events: [] }; }
  };
};
await loadHistory();
return { managed: dump(els.managed), history: dump(els.history) };
"""
    )
    assert "cannot be read" in _texts(result["managed"])
    assert "Nothing is managed" not in _texts(result["managed"])
    assert "No events yet" not in _texts(result["history"])


def test_copy_yaml_selects_the_text_when_copying_is_blocked() -> None:
    result = _run_ui(
        _card_scenario(
            _ui_item(None),
            """
await click(card(), "Copy YAML");
return { selected: selected, card: dump(card()) };
""",
        )
    )
    assert result["selected"] == ["- alias: x"]
    assert "Ctrl+C" in _texts(result["card"])


def test_new_ui_strings_exist_in_both_languages() -> None:
    strings = _run_ui("return I18N;")
    english, spanish = strings["en"], strings["es"]
    assert set(english) == set(spanish)
    dynamic = {
        "state_": get_args(ProposalState),
        "ev_": get_args(EventType),
        "reason_": get_args(PolicyReason.model_fields["code"].annotation),
        "check_": set(get_args(ConstraintResult.model_fields["code"].annotation))
        - {"ok", "none_found", "related_automations"},
    }
    for prefix, codes in dynamic.items():
        for code in codes:
            assert prefix + code in english
    html = INDEX_HTML.read_text(encoding="utf-8")
    for key in re.findall(r'\bt\("(\w+)"\)|key: "(\w+)"', html):
        assert "".join(key) in english


def test_private_entity_in_config_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "advisor.yaml"
    path.write_text(
        "entities:\n  grid_import: device_tracker.exemplar_phone\n"
        "tariff:\n  kind: flat\n  import_rate_eur_per_kwh: 0.1\n",
        encoding="utf-8",
    )
    response = _client(
        ServeSettings(config_path=path, no_llm=True, source_factory=DemoDataSource)
    ).post("/api/analyze", json={})
    assert response.status_code == 400
    assert main(["analyze", "--config", str(path), "--no-llm"]) != 0
    for text in (response.json()["error"], capsys.readouterr().err):
        assert "entities.grid_import" in text
        assert "private domains" in text
        assert "exemplar" not in text
        assert "Traceback" not in text


def test_private_entity_override_is_a_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    client = _client(_demo_settings(ev_charger_entity="person.alex_exemplar"))
    response = client.post("/api/analyze", json={})
    assert response.status_code == 400
    code = main(["analyze", "--demo", "--no-llm", "--ev-charger-entity", "person.alex_exemplar"])
    assert code != 0
    for text in (response.json()["error"], capsys.readouterr().err):
        assert "ev_charger" in text
        assert "private domains" in text
        assert "exemplar" not in text


def test_slow_scan_does_not_hold_back_a_finished_report(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("energy_advisor.web.app.SCAN_GRACE_SECONDS", 0.05, raising=False)
    release = threading.Event()
    released: list[bool] = []

    def scan() -> HomeInventory:
        released.append(release.wait(timeout=5))
        return demo_home_inventory()

    app = create_app(_demo_settings(inventory_factory=scan))

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            try:
                return await client.post("/api/analyze", json={})
            finally:
                release.set()

    with caplog.at_level(logging.WARNING):
        response = asyncio.run(run())

    assert response.status_code == 200
    assert response.json()["inventory"]["status"] == "unavailable"
    assert response.json()["findings"]
    assert released == [True]
    assert "home inventory scan did not finish" in caplog.text


def test_cancelling_the_request_while_waiting_for_the_scan_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    closed = threading.Event()
    errors: list[object] = []

    class ClosingSource(DemoDataSource):
        def close(self) -> None:
            closed.set()

    def scan() -> None:
        release.wait(timeout=5)
        raise RuntimeError("late failure")

    app = create_app(_demo_settings(source_factory=ClosingSource, inventory_factory=scan))

    async def run() -> None:
        asyncio.get_running_loop().set_exception_handler(lambda _loop, ctx: errors.append(ctx))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            task = asyncio.create_task(client.post("/api/analyze", json={}))
            await asyncio.sleep(0.5)
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closed.wait(timeout=5)
            release.set()
            await asyncio.sleep(0.2)

    asyncio.run(run())
    gc.collect()
    assert errors == []


_CLIMATE = "climate.living_room"


def _event_settings(tmp_path: Path, **overrides: object) -> ServeSettings:
    values: dict[str, object] = {
        "inventory_factory": demo_home_inventory,
        "events_db": tmp_path / "events.db",
    }
    values.update(overrides)
    return replace(_config_settings(), **values)  # type: ignore[arg-type]


def _event_rows(path: Path) -> list[tuple[object, ...]]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT * FROM events ORDER BY seq").fetchall()
    finally:
        connection.close()


def _automations(payload: dict) -> list[dict]:
    found = [item for item in payload["proposals"] if item["kind"] == "automation"]
    assert found
    return found


def _conflicts(payload: dict) -> list[dict]:
    found = [
        result
        for item in _automations(payload)
        for result in item["constraints"]["results"]
        if result["check"] == "automation_conflict"
    ]
    assert found
    return found


def _with_proposal(monkeypatch: pytest.MonkeyPatch, extra: AutomationProposal) -> None:
    def build(*args: object, **kwargs: object) -> object:
        return (*build_proposals(*args, **kwargs), extra)  # type: ignore[arg-type]

    monkeypatch.setattr("energy_advisor.web.app.build_proposals", build)


def _setpoint_proposal(temperature: float) -> AutomationProposal:
    return AutomationProposal(
        id="inventory:test_setpoint",
        source="inventory",
        code="test_setpoint",
        title="Test",
        summary="Test",
        affected_entities=(_CLIMATE,),
        automations=(
            AutomationSpec(
                alias="Test",
                description="Test",
                triggers=(AutomationTrigger(at="23:00:00"),),
                actions=(
                    AutomationAction(
                        action="climate.set_temperature",
                        entity_id=_CLIMATE,
                        temperature=temperature,
                    ),
                ),
            ),
        ),
    )


def test_every_proposal_has_policy_and_constraints() -> None:
    payload = _analyze(_client())
    assert payload["events"] == {"status": "disabled", "appended": 0}
    assert {item["kind"] for item in payload["proposals"]} == {"manual", "automation"}
    for item in payload["proposals"]:
        if item["kind"] == "manual":
            assert item["policy"] == {"outcome": "read_only", "reasons": []}
            assert item["constraints"] == {"verdict": "allowed", "results": []}
        else:
            assert item["policy"] == {
                "outcome": "proposal_only",
                "reasons": [{"code": "automation_apply_disabled", "subject": ""}],
            }
            assert item["constraints"]["verdict"] == "allowed"
            assert item["constraints"]["results"]
    setback = next(
        item for item in _automations(payload) if item["code"] == "climate_night_setback"
    )
    base = {"entity_id": _CLIMATE, "status": "pass", "related": [], "related_total": 0}
    assert setback["constraints"]["results"] == [
        {"check": "entity_available", "code": "ok", **base},
        {"check": "setpoint_bounds", "code": "ok", **base},
        {"check": "automation_conflict", "code": "none_found", **base},
    ]


def test_apply_flag_changes_only_the_policy_outcome() -> None:
    off = _analyze(_client())["proposals"]
    on = _analyze(_client(_demo_settings(allow_automation_apply=True)))["proposals"]
    assert len(off) == len(on)
    for before, after in zip(off, on, strict=True):
        expected = before["policy"]
        if before["kind"] == "automation":
            expected = {"outcome": "approval_required", "reasons": []}
        assert after["policy"] == expected
        assert {**after, "policy": None} == {**before, "policy": None}


def test_failed_constraint_gives_a_blocked_verdict_even_with_the_apply_flag_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _with_proposal(monkeypatch, _setpoint_proposal(30.0))
    payload = _analyze(
        TestClient(create_app(_event_settings(tmp_path, allow_automation_apply=True)))
    )
    blocked = payload["proposals"][-1]
    assert blocked["id"] == "inventory:test_setpoint"
    assert blocked["policy"]["outcome"] == "approval_required"
    assert blocked["constraints"]["verdict"] == "blocked"
    assert "setpoint_out_of_range" in [r["code"] for r in blocked["constraints"]["results"]]
    # A blocked proposal is still recorded.
    assert payload["events"] == {"status": "ok", "appended": len(payload["proposals"])}


def test_repeated_analysis_appends_nothing(tmp_path: Path) -> None:
    client = TestClient(create_app(_event_settings(tmp_path)))
    first = _analyze(client)
    assert first["events"] == {"status": "ok", "appended": len(first["proposals"])}
    assert first["events"]["appended"] > 0
    assert _analyze(client)["events"] == {"status": "ok", "appended": 0}
    # A restart does not record them again either.
    restarted = TestClient(create_app(_event_settings(tmp_path)))
    assert _analyze(restarted)["events"] == {"status": "ok", "appended": 0}
    assert len(_event_rows(tmp_path / "events.db")) == first["events"]["appended"]


def test_language_change_appends_nothing(tmp_path: Path) -> None:
    client = TestClient(create_app(_event_settings(tmp_path)))
    english = _analyze(client, language="en")
    spanish = _analyze(client, language="es")
    assert english["proposals"][0]["title"] != spanish["proposals"][0]["title"]
    assert english["events"]["appended"] > 0
    assert spanish["events"] == {"status": "ok", "appended": 0}


def test_event_log_holds_no_names(tmp_path: Path) -> None:
    client = TestClient(create_app(_event_settings(tmp_path)))
    proposals = _analyze(client)["proposals"] + _analyze(client, language="es")["proposals"]
    names = {
        item["attributes"]["friendly_name"]
        for item in demo_inventory_states()
        if item["attributes"].get("friendly_name")
    }
    names.update(item["title"] for item in proposals)
    stored = b"".join(path.read_bytes() for path in tmp_path.iterdir())
    assert _CLIMATE.encode() in stored  # the ids are there
    for name in names:
        assert name.encode() not in stored


def test_events_are_recorded_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[int] = []

    def record(_store: object, items: object) -> int:
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        calls.append(len(list(items)))  # type: ignore[call-overload]
        return 0

    monkeypatch.setattr("energy_advisor.web.app.EventStore.record_created", record)
    payload = _analyze(TestClient(create_app(_event_settings(tmp_path))))
    assert calls == [len(payload["proposals"])]


@pytest.mark.parametrize("problem", ["not_a_database", "directory", "missing_parent", "removed"])
def test_unusable_event_db_keeps_the_report(
    problem: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "events.db"
    if problem == "not_a_database":
        path.write_bytes(b"not a database " * 100)
    elif problem == "directory":
        path.mkdir()
    elif problem == "missing_parent":
        path = tmp_path / "missing" / "events.db"
    before = path.read_bytes() if path.is_file() else None

    with caplog.at_level(logging.WARNING):
        client = TestClient(create_app(_event_settings(tmp_path, events_db=path)))
        if problem == "removed":  # usable at startup, gone at the first write
            for item in tmp_path.iterdir():
                item.unlink()
        payload = _analyze(client)

    assert payload["events"] == {"status": "unavailable", "appended": 0}
    assert payload["findings"]
    for item in _automations(payload):
        assert item["policy"]["outcome"] == "proposal_only"
    assert "EventStoreError" in caplog.text
    assert str(tmp_path) not in caplog.text
    if before is not None:
        assert path.read_bytes() == before
    if problem == "removed":
        assert not path.exists()


def test_broken_chain_is_reported_and_not_extended(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "events.db"
    _analyze(TestClient(create_app(_event_settings(tmp_path))))
    connection = sqlite3.connect(path)
    with connection:
        (trigger,) = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'events_no_update'"
        ).fetchone()
        connection.execute("DROP TRIGGER events_no_update")
        # The first proposal now looks unrecorded, so a write would add a row.
        connection.execute("UPDATE events SET payload_hash = 'edited' WHERE seq = 1")
        connection.execute(trigger)  # without it the file is refused, not read
    connection.close()
    before = _event_rows(path)

    with caplog.at_level(logging.WARNING):
        payload = _analyze(TestClient(create_app(_event_settings(tmp_path))))

    assert payload["events"] == {"status": "chain_broken", "appended": 0}
    assert payload["proposals"]
    assert _event_rows(path) == before
    assert "hash chain is broken" in caplog.text


@pytest.mark.parametrize("failing", ["evaluate", "run_constraints"])
def test_evaluation_failure_blocks_the_proposal_and_keeps_the_report(
    failing: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("raw-state-data")

    monkeypatch.setattr(f"energy_advisor.web.app.{failing}", boom)
    with caplog.at_level(logging.WARNING):
        payload = _analyze(TestClient(create_app(_event_settings(tmp_path))))

    assert payload["findings"]
    assert payload["proposals"]
    for item in payload["proposals"]:
        assert item["policy"] == {
            "outcome": "blocked",
            "reasons": [{"code": "evaluation_failed", "subject": ""}],
        }
        assert item["constraints"] is None
    assert payload["events"] == {"status": "ok", "appended": len(payload["proposals"])}
    assert "RuntimeError" in caplog.text
    assert "raw-state-data" not in caplog.text


def test_automation_proposal_without_automations_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = AutomationProposal.model_construct(
        **{**dict(_setpoint_proposal(20.0)), "automations": ()}
    )
    _with_proposal(monkeypatch, empty)
    proposals = _analyze(_client())["proposals"]
    assert proposals[-1]["policy"]["reasons"] == [{"code": "evaluation_failed", "subject": ""}]
    assert proposals[-1]["policy"]["outcome"] == "blocked"
    assert proposals[-1]["constraints"] is None
    assert proposals[0]["constraints"] is not None


def test_unloadable_policy_fails_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_kwargs: object) -> None:
        raise ValueError("policy file is broken")

    monkeypatch.setattr("energy_advisor.web.app.load_default_policy", boom)
    with pytest.raises(ValueError, match="policy file is broken"):
        create_app(_demo_settings())


def test_demo_opens_no_socket_and_no_db(monkeypatch: pytest.MonkeyPatch) -> None:
    # With credentials set, a wrong turn would reach for the network.
    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("HA_TOKEN", "test-token")
    calls: list[str] = []
    for target in (
        "energy_advisor.inventory.transport._connect",
        "energy_advisor.web.app.read_related_automations_from_env",
        "energy_advisor.web.app.EventStore",
    ):
        monkeypatch.setattr(target, lambda *a, _name=target, **k: calls.append(_name))

    payload = _analyze(_client())

    assert calls == []
    assert payload["events"] == {"status": "disabled", "appended": 0}
    assert {item["code"] for item in _conflicts(payload)} == {"none_found"}


def test_injected_inventory_never_reads_related(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        "energy_advisor.web.app.read_related_automations_from_env", calls.append
    )
    client = TestClient(create_app(_config_settings(inventory_factory=demo_home_inventory)))
    payload = _analyze(client)
    assert calls == []
    for item in _conflicts(payload):
        assert (item["status"], item["code"]) == ("unknown", "related_unavailable")
    assert {item["constraints"]["verdict"] for item in _automations(payload)} == {"unverified"}


def test_live_read_covers_action_targets_and_names_only_inventory_automations(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[tuple[str, ...]] = []

    def read(entity_ids: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        calls.append(tuple(entity_ids))
        return {_CLIMATE: ("automation.porch_light_at_sunset", "automation.alex_exemplar_home")}

    monkeypatch.setattr(
        "energy_advisor.web.app.scan_home_inventory_from_env", demo_home_inventory
    )
    monkeypatch.setattr(
        "energy_advisor.web.app.scan_climate_inventory_from_env", demo_home_inventory
    )
    monkeypatch.setattr("energy_advisor.web.app.read_related_automations_from_env", read)
    with caplog.at_level(logging.DEBUG):
        response = TestClient(create_app(_config_settings())).post("/api/analyze", json={})

    # The open window is in a manual proposal, so it is not read.
    assert calls == [(_CLIMATE,)]
    (conflict,) = _conflicts(response.json())
    assert conflict["status"] == "warn"
    assert conflict["related"] == ["automation.porch_light_at_sunset"]
    assert conflict["related_total"] == 2
    assert "alex_exemplar_home" not in response.text + caplog.text
    assert "porch_light_at_sunset" not in caplog.text


def test_failed_related_read_is_unknown(caplog: pytest.LogCaptureFixture) -> None:
    def read(_entity_ids: object) -> None:
        raise RuntimeError("automation.alex_exemplar_home")

    with caplog.at_level(logging.WARNING):
        payload = _analyze(_client(_demo_settings(related_factory=read)))
    assert {item["code"] for item in _conflicts(payload)} == {"related_unavailable"}
    assert "RuntimeError" in caplog.text
    assert "alex_exemplar_home" not in caplog.text


def test_slow_related_read_is_unknown(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("energy_advisor.web.app.RELATED_WAIT_SECONDS", 0.05)
    release = threading.Event()
    released: list[bool] = []

    def read(entity_ids: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        released.append(release.wait(timeout=10))
        return {entity_id: () for entity_id in entity_ids}

    try:
        with caplog.at_level(logging.WARNING):
            payload = _analyze(_client(_demo_settings(related_factory=read)))
        # The response and the loop shutdown both finished while the read still hung.
        assert released == []
    finally:
        release.set()
    assert {item["code"] for item in _conflicts(payload)} == {"related_unavailable"}
    assert "related automation read did not finish" in caplog.text


def test_related_read_runs_on_a_daemon_thread() -> None:
    daemon: list[bool] = []

    def read(_entity_ids: object) -> dict[str, tuple[str, ...]]:
        daemon.append(threading.current_thread().daemon)
        return {}

    # A new thread inherits the flag, and TestClient's loop thread is a daemon.
    assert not threading.current_thread().daemon
    asyncio.run(_read_related(read, (_CLIMATE,)))

    # A hung read must not keep the process alive.
    assert daemon == [True]


@pytest.mark.parametrize("mode", ["unscanned", "no_eligible_device"])
def test_no_automation_proposals_means_no_related_read(mode: str) -> None:
    calls: list[object] = []
    inventory = None if mode == "unscanned" else HomeInventory()
    client = _client(
        _demo_settings(inventory_factory=lambda: inventory, related_factory=calls.append)
    )
    payload = _analyze(client)
    assert payload["proposals"]
    assert {item["kind"] for item in payload["proposals"]} == {"manual"}
    assert calls == []


def test_new_fields_never_reach_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str] = []

    def spy(model: FunctionModel) -> FunctionModel:
        inner = model.function
        assert inner is not None

        def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(repr(messages) + repr(info))
            return inner(messages, info)  # type: ignore[return-value]

        return FunctionModel(script)

    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda *args, **kwargs: spy(_offline_report_model()),
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
        lambda *args, **kwargs: spy(_offline_qa_model()),
    )
    client = TestClient(
        create_app(
            _event_settings(
                tmp_path,
                no_llm=False,
                model="ollama:llama3.2",
                allow_automation_apply=True,
                related_factory=lambda ids: {
                    item: ("automation.porch_light_at_sunset",) for item in ids
                },
            )
        )
    )
    analyze = client.post("/api/analyze", json={})
    assert analyze.status_code == 200
    analysis_calls = len(seen)
    ask = client.post("/api/ask", json={"question": "Which automations should I apply?"})
    assert ask.status_code == 200
    assert 0 < analysis_calls < len(seen)

    digests = [item["approval"]["digest"] for item in _automations(analyze.json())]
    markers = (
        *digests,
        "automation.porch_light_at_sunset",
        "approval_required",
        "related_automations",
        "entity_available",
        "verdict",
        "appended",
    )
    for marker in markers:
        assert marker in analyze.text  # the response has it
        assert marker not in "".join(seen)  # the model never did


class _ReadOnlyHaSocket:
    """A Home Assistant WebSocket that answers reads and keeps every message sent."""

    def __init__(self, sent: list[dict[str, object]]) -> None:
        self.sent = sent
        self.replies: list[dict[str, object]] = [{"type": "auth_required"}]

    def send(self, message: str) -> None:
        request = json.loads(message)
        self.sent.append(request)
        if request["type"] == "auth":
            self.replies.append({"type": "auth_ok"})
            return
        result: object = demo_entity_registry()
        if request["type"] == "search/related":
            result = {"automation": ["automation.porch_light_at_sunset"]}
        self.replies.append(
            {"id": request["id"], "type": "result", "success": True, "result": result}
        )

    def recv(self, timeout: float | None = None) -> str:
        del timeout
        return json.dumps(self.replies.pop(0))

    def close(self) -> None:
        return None


def test_analysis_sends_no_home_assistant_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[dict[str, object]] = []
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.url.path == "/api/states":
            return httpx.Response(200, json=demo_inventory_states())
        return _live_handler(request)

    def client_factory(**kwargs: object) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_HTTPX_CLIENT(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("HA_TOKEN", "test-token")
    monkeypatch.setattr(httpx, "Client", client_factory)
    monkeypatch.setattr(
        "energy_advisor.inventory.transport._connect",
        lambda *args, **kwargs: _ReadOnlyHaSocket(sent),
    )
    settings = ServeSettings(
        config_path=EXAMPLE,
        no_llm=True,
        timezone="Europe/Madrid",
        days=1,
        allow_automation_apply=True,
        events_db=tmp_path / "events.db",
    )

    payload = _analyze(TestClient(create_app(settings)))

    (conflict,) = _conflicts(payload)
    assert conflict["code"] == "related_automations"
    for item in _automations(payload):
        assert item["approval"]["actions"] == ["approve", "reject"]
    assert methods and set(methods) == {"GET"}
    commands = {message["type"] for message in sent}
    assert "search/related" in commands
    assert commands <= _READ_ONLY_COMMANDS | {"auth"}


def test_approval_fields_follow_policy_verdict_and_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _with_proposal(monkeypatch, _setpoint_proposal(30.0))  # blocked by the constraints
    settings = _event_settings(
        tmp_path, allow_automation_apply=True, related_factory=demo_related_automations
    )
    app = create_app(settings)
    client = TestClient(app)
    store = EventStore(tmp_path / "events.db")

    def approvals() -> dict[str, dict]:
        return {item["id"]: item["approval"] for item in _automations(_analyze(client))}

    first = _analyze(client)
    for item in first["proposals"]:
        if item["kind"] == "manual":
            assert item["approval"] is None
    blocked = first["proposals"][-1]["approval"]
    assert blocked["actions"] == ["reject"]

    target = _automations(first)[0]
    proposal = app.state.session.snapshot.automations[target["id"]]
    assert target["approval"] == {
        "digest": approval_digest(planned_writes(proposal)),
        "version": 1,  # read after proposal_created was recorded
        "state": "pending",
        "actions": ["approve", "reject"],
    }

    def log(type: EventType, digest: str = target["approval"]["digest"]) -> dict:
        version = store.events(proposal.id)[-1].version
        store.append(
            proposal_id=proposal.id, type=type, payload_hash=digest, expected_version=version
        )
        found = approvals()[proposal.id]
        assert found["version"] == version + 1
        return found

    expected: tuple[tuple[EventType, str, list[str]], ...] = (
        ("automation_apply_failed", "failed", ["approve", "reject"]),
        ("proposal_approved", "interrupted", ["remove"]),
        ("automation_applied", "applied", ["disable", "remove"]),
        ("automation_disabled", "disabled", ["remove"]),
        ("automation_rollback_failed", "cleanup_needed", ["remove"]),
        ("automation_removed", "removed", ["approve", "reject"]),
    )
    for event_type, state, actions in expected:
        found = log(event_type)
        assert (found["state"], found["actions"]) == (state, actions)

    rejected = log("proposal_rejected", payload_hash(proposal))
    assert (rejected["state"], rejected["actions"]) == ("rejected", ["approve"])
    stale = log("proposal_rejected", "0" * 64)  # a rejection of other content
    assert (stale["state"], stale["actions"]) == ("pending", ["approve", "reject"])

    monkeypatch.setattr(app.state.gateway, "in_flight", lambda _id: True)
    applying = log("proposal_approved")
    assert (applying["state"], applying["actions"]) == ("applying", [])


def test_approval_with_the_apply_flag_off_omits_only_approve(tmp_path: Path) -> None:
    client = TestClient(create_app(_event_settings(tmp_path)))
    target = _automations(_analyze(client))[0]
    assert target["approval"]["actions"] == ["reject"]

    EventStore(tmp_path / "events.db").append(
        proposal_id=target["id"],
        type="automation_applied",
        payload_hash=target["approval"]["digest"],
        expected_version=1,
    )
    # Rollback stays available without the flag.
    assert _automations(_analyze(client))[0]["approval"]["actions"] == ["disable", "remove"]


def test_unverified_verdict_omits_approve(tmp_path: Path) -> None:
    # An injected home has no related-automation read, so the conflict check is unknown.
    client = TestClient(create_app(_event_settings(tmp_path, allow_automation_apply=True)))
    target = _automations(_analyze(client))[0]
    assert target["constraints"]["verdict"] == "unverified"
    assert target["approval"]["actions"] == ["reject"]


def test_manual_and_demo_have_no_approval(tmp_path: Path) -> None:
    for settings in (
        _demo_settings(allow_automation_apply=True),
        _event_settings(tmp_path, allow_automation_apply=True, events_db=None),
        _event_settings(tmp_path, allow_automation_apply=True, events_db=tmp_path),
    ):
        app = create_app(settings)
        assert app.state.gateway is None
        payload = _analyze(TestClient(app))
        assert _automations(payload)
        assert [item["approval"] for item in payload["proposals"]] == [None] * len(
            payload["proposals"]
        )


def test_unreadable_log_gives_no_approval_and_keeps_the_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise EventStoreError("cannot read")

    monkeypatch.setattr("energy_advisor.web.app.EventStore.events", boom)
    client = TestClient(create_app(_event_settings(tmp_path, allow_automation_apply=True)))

    payload = _analyze(client)

    assert payload["findings"]
    assert all(item["approval"] is None for item in payload["proposals"])


def test_protected_entities_setting_blocks_proposals() -> None:
    settings = _demo_settings(protected_entities=("*.*",))

    proposals = _analyze(_client(settings))["proposals"]

    automations = [item for item in proposals if item["kind"] == "automation"]
    assert automations
    for item in automations:
        assert item["policy"]["outcome"] == "blocked"
        assert {reason["code"] for reason in item["policy"]["reasons"]} == {"entity_protected"}


_PROPOSAL_PATHS = (
    "/api/proposals",
    "/api/proposals/",
    "/api/proposals/history",
    "/api/proposals/some%3Aid/approve",
    "/api/proposals/a%2Fb/remove",
)
_SUPERVISOR = "172.30.32.2"
_OTHER_CONTAINER = "172.30.33.7"


def _peer_client(app: FastAPI, peer: str, host: str = "127.0.0.1:8099") -> TestClient:
    """A client whose socket peer and ``Host`` header are the given ones."""
    return TestClient(app, base_url=f"http://{host}", client=(peer, 50000))


def _ingress_app() -> FastAPI:
    return create_app(
        _demo_settings(write_clients=frozenset({"127.0.0.1", "::1", _SUPERVISOR}))
    )


@pytest.mark.parametrize("path", _PROPOSAL_PATHS)
def test_other_container_cannot_reach_proposal_routes(path: str) -> None:
    app = _ingress_app()
    outsider = _peer_client(app, _OTHER_CONTAINER, "energy:8099")
    for method in ("GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"):
        assert outsider.request(method, path).status_code == 403
    for peer in (_SUPERVISOR, f"::ffff:{_SUPERVISOR}"):
        allowed = _peer_client(app, peer, "homeassistant.local:8123")
        # Past the guard, an action route asks for JSON, the history only takes GET and
        # the other paths do not exist.
        expected = 415 if path.endswith("/approve") else 405 if path.endswith("/history") else 404
        assert allowed.post(path).status_code == expected
    # An unparsable peer is refused too.
    assert _peer_client(app, "testclient").get(path).status_code == 403


def test_forged_forwarded_and_ingress_headers_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _ingress_app()
    outsider = _peer_client(app, _OTHER_CONTAINER)
    forged = {
        "X-Forwarded-For": _SUPERVISOR,
        "X-Real-IP": "127.0.0.1",
        "Forwarded": f"for={_SUPERVISOR}",
        "X-Forwarded-Host": "localhost",
        "X-Ingress-Path": "/api/hassio_ingress/abc123",
    }
    assert outsider.post("/api/proposals/x/approve", headers=forged).status_code == 403
    # An ingress path moves where the router starts matching; the guard must follow.
    shifted = {"X-Ingress-Path": "/shift"}
    assert outsider.get("/shift/api/proposals/x", headers=shifted).status_code == 403

    mounted = FastAPI()
    mounted.mount("/mounted", create_app(_demo_settings()))
    assert _peer_client(mounted, _OTHER_CONTAINER).get("/mounted/api/proposals").status_code == 403

    started: dict[str, object] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.update(kwargs))
    run_server(_demo_settings(), host="0.0.0.0", port=8099)
    assert started["proxy_headers"] is False


def test_loopback_requires_loopback_host() -> None:
    app = create_app(_demo_settings())
    path = "/api/proposals/x/approve"
    for peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        for host in ("127.0.0.1:8099", "localhost:8099", "LOCALHOST", "[::1]:8099"):
            response = _peer_client(app, peer).post(path, headers={"Host": host})
            assert response.status_code == 415  # past the guard: no JSON body, (peer, host)
        for host in (
            "evil.example",
            "evil.example:8099",
            "127.0.0.1.evil.example",
            "localhost.evil.example",
            "[::1].evil.example",
            "localhost:8099@evil.example",
            "172.30.32.2",
            "",
        ):
            response = _peer_client(app, peer).post(path, headers={"Host": host})
            assert response.status_code == 403, (peer, host)


def test_health_stays_open() -> None:
    outsider = _peer_client(_ingress_app(), _OTHER_CONTAINER, "energy:8099")
    assert outsider.get("/api/health").status_code == 200
    # Only the prefix itself is guarded, not every name that starts like it.
    assert outsider.get("/api/proposalsx").status_code == 404


def test_write_client_must_be_an_ip_address() -> None:
    for bad in ("localhost", "172.30.32.0/24", ""):
        with pytest.raises(ValueError, match="--write-client"):
            create_app(_demo_settings(write_clients=frozenset({bad})))
