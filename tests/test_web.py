"""Local web UI, Ingress routing, and serve CLI. No live HA or real LLM."""

from __future__ import annotations

from pathlib import Path

import httpx
import pydantic_ai.models as pydantic_models
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.messages import ModelMessage, TextPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from energy_advisor.agent.deps import AdvisorDeps, FindingView, PeriodMetrics, SensorHealth
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.cli import build_parser, main
from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.demo_data import DemoDataSource, demo_advisor_config
from energy_advisor.discovery import DiscoveryResult
from energy_advisor.ha_client import HomeAssistantClient
from energy_advisor.web.app import ServeSettings, create_app, safe_ingress_path

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"
INDEX_HTML = (
    Path(__file__).resolve().parents[1] / "src" / "energy_advisor" / "web" / "index.html"
)


@pytest.fixture(autouse=True)
def _offline_pydantic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pydantic_models, "ALLOW_MODEL_REQUESTS", False)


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


def _honest_report_from_tools(
    metrics: PeriodMetrics,
    findings: list[FindingView],
    health: SensorHealth,
) -> EnergyReport:
    recommendations = [
        Recommendation(
            finding_type=finding.code,
            title=finding.title,
            action="Review this finding against the meter data.",
            estimated_savings_eur=finding.estimated_impact_eur,
            confidence="high",
            evidence=finding.title,
        )
        for finding in findings
        if finding.estimated_impact_eur is not None
    ]
    gaps = [
        DataGap(
            entity_id=sensor.entity_id,
            description=f"{sensor.entity_id} is {sensor.state}",
            impact="Battery advice is incomplete.",
        )
        for sensor in health.unavailable_sensors
    ]
    if health.missing_import_hours:
        gaps.append(
            DataGap(
                entity_id="sensor.grid_import_kwh",
                description=f"Grid import is missing for {health.missing_import_hours} hours",
                impact="Import totals are partial.",
            )
        )
    return EnergyReport(
        summary="Demo week totals from the deterministic engine.",
        period_days=metrics.period_days,
        total_cost_eur=metrics.total_cost_eur,
        total_import_kwh=metrics.total_import_kwh,
        total_export_kwh=metrics.total_export_kwh,
        self_consumption_pct=metrics.self_consumption_pct,
        recommendations=recommendations,
        data_gaps=gaps,
    )


def _offline_report_model() -> FunctionModel:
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
        metrics = PeriodMetrics.model_validate(returns["get_period_metrics"])
        findings = [FindingView.model_validate(item) for item in returns["get_detected_findings"]]
        health = SensorHealth.model_validate(returns["get_sensor_health"])
        report = _honest_report_from_tools(metrics, findings, health)
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, report.model_dump(mode="json"))])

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
    assert "Run / Refresh Analysis" in body
    assert "./api/analyze" in body
    assert "./api/ask" in body
    assert "./api/health" in body
    assert "cdn." not in body.lower()
    assert "innerHTML" not in body
    assert "textContent" in body
    assert "#1d4ed8" in body
    assert "#ea580c" in body
    assert "dashed" not in body
    assert "dotted" not in body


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
    assert payload["findings"]
    assert payload["sensor_health"]["unavailable_sensors"]
    assert payload["report"] is None
    health = client.get("/api/health").json()
    assert health["has_snapshot"] is True
    assert health["ask_enabled"] is False


def test_analyze_demo_with_offline_function_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda model_name=None, timeout=None: _offline_report_model(),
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
        lambda: DiscoveryResult(config=config, yaml_text="unused"),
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
    assert "test-token" not in auto_response.text


def test_ask_happy_path_reuses_cached_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    source = CountingSource()
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
        lambda model_name=None, timeout=None: _offline_report_model(),
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
        lambda model_name=None, timeout=None: _offline_qa_model(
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

    root = FastAPI()
    root.mount("/api/hassio_ingress/abc123", create_app(_demo_settings()))
    mounted = TestClient(root)
    mounted_health = mounted.get("/api/hassio_ingress/abc123/api/health")
    assert mounted_health.status_code == 200
    mounted_index = mounted.get("/api/hassio_ingress/abc123/")
    assert mounted_index.status_code == 200
    assert "./api/analyze" in mounted_index.text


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
    monkeypatch.setenv("HA_TOKEN", token)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "openai:gpt-4o-mini")

    def boom(*_args: object, **_kwargs: object) -> EnergyReport:
        raise ValueError(f"provider rejected {token} and {api_key}")

    monkeypatch.setattr("energy_advisor.web.app.run_analysis", boom)
    client = _client(_demo_settings(no_llm=False, model="openai:gpt-4o-mini"))
    response = client.post("/api/analyze", json={"no_llm": False})
    assert response.status_code == 400
    assert token not in response.text
    assert api_key not in response.text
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
