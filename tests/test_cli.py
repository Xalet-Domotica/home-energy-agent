"""CLI, formatters, and expected user-error handling. No live model calls."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import httpx
import pydantic_ai.models as pydantic_models
import pytest
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel

from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.cli import build_parser, main
from energy_advisor.config import AdvisorConfig
from energy_advisor.demo_data import DemoDataSource, demo_advisor_config
from energy_advisor.formatters import format_energy_report, format_eur, format_kwh
from energy_advisor.ha_client import HomeAssistantClient
from energy_advisor.web.app import ServeSettings, create_app

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


@pytest.fixture(autouse=True)
def _offline_pydantic_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pydantic_models, "ALLOW_MODEL_REQUESTS", False)


def _demo_deps() -> AdvisorDeps:
    return AdvisorDeps(config=demo_advisor_config(), data_source=DemoDataSource(), days=7)


def _honest_report(deps: AdvisorDeps | None = None) -> EnergyReport:
    deps = deps or _demo_deps()
    metrics = deps.period_metrics()
    findings = deps.findings()
    health = deps.sensor_health()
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
                entity_id=deps.config.entities.grid_import,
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


def _offline_model() -> FunctionModel:
    def script(messages: list[object], info: object) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart("Demo week totals from the deterministic engine.")])

    return FunctionModel(script)


@pytest.mark.parametrize("output_format", ["markdown", "text", "json"])
@pytest.mark.parametrize("language", ["en", "es"])
def test_analyze_demo_no_llm_formats_and_languages(
    output_format: str,
    language: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "analyze",
            "--demo",
            "--no-llm",
            "--format",
            output_format,
            "--language",
            language,
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    deps = _demo_deps()
    metrics = deps.period_metrics()
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["mode"] == "deterministic"
        assert payload["language"] == language
        assert payload["period_days"] == 7
        assert payload["metrics"]["total_cost_eur"] == format(metrics.total_cost_eur, "f")
        assert payload["metrics"]["total_import_kwh"] == format(metrics.total_import_kwh, "f")
        assert payload["findings"]
        assert payload["sensor_health"]["missing_import_hours"] == metrics.missing_import_hours
        return

    if language == "en":
        assert "Home energy summary" in captured.out
        assert "Period metrics" in captured.out
        assert "Findings" in captured.out
        assert "Sensor health" in captured.out
    else:
        assert "Resumen de energía del hogar" in captured.out
        assert "Métricas del periodo" in captured.out
        assert "Hallazgos" in captured.out
        assert "Salud de sensores" in captured.out
    assert format_kwh(metrics.total_import_kwh) in captured.out
    assert format_eur(metrics.total_cost_eur) in captured.out
    assert "sensor.battery_soc" in captured.out
    if output_format == "markdown":
        assert captured.out.startswith("# ")
    else:
        assert not captured.out.startswith("# ")


def test_analyze_demo_accepts_an_explicit_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--config", str(EXAMPLE), "--format", "json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["metrics"]["period_days"] == 7


def test_llm_mode_uses_monkeypatched_run_analysis(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = _honest_report()
    seen: dict[str, object] = {}

    def fake_run(
        config: AdvisorConfig,
        data_source: object,
        *,
        days: int = 7,
        model: str | None = None,
        language: str = "en",
        timezone: str | None = None,
        timeout: float | None = None,
    ) -> EnergyReport:
        seen["days"] = days
        seen["model"] = model
        seen["language"] = language
        seen["timezone"] = timezone
        seen["timeout"] = timeout
        seen["demo"] = isinstance(data_source, DemoDataSource)
        return report

    monkeypatch.setattr("energy_advisor.cli.run_analysis_sync", fake_run)
    code = main(
        [
            "analyze",
            "--demo",
            "--model",
            "ollama:llama3.2",
            "--language",
            "es",
            "--timeout",
            "12.5",
            "--timezone",
            "Europe/Madrid",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["mode"] == "llm"
    assert payload["language"] == "es"
    assert payload["report"]["total_cost_eur"] == format(report.total_cost_eur, "f")
    assert seen == {
        "days": 7,
        "model": "ollama:llama3.2",
        "language": "es",
        "timezone": "Europe/Madrid",
        "timeout": 12.5,
        "demo": True,
    }


def test_llm_mode_runs_an_offline_function_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
            lambda *args, **kwargs: _offline_model(),
    )
    code = main(["analyze", "--demo", "--model", "ollama:llama3.2", "--format", "markdown"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Home energy report" in captured.out
    assert "Recommendations" in captured.out
    report = _honest_report()
    assert format_eur(report.total_cost_eur) in captured.out
    assert "sensor.battery_soc" in captured.out


def test_missing_config_without_demo_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--no-llm"])
    captured = capsys.readouterr()
    assert code != 0
    assert "--config" in captured.err
    assert "--demo" in captured.err
    assert captured.out == ""
    assert "Traceback" not in captured.err


def test_days_zero_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--days", "0"])
    captured = capsys.readouterr()
    assert code != 0
    assert "positive" in captured.err.lower() or "days" in captured.err.lower()
    assert "Traceback" not in captured.err


def test_live_mode_requires_home_assistant_env(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    code = main(["analyze", "--config", str(EXAMPLE), "--no-llm"])
    captured = capsys.readouterr()
    assert code != 0
    assert "HA_URL" in captured.err
    assert "HA_TOKEN" in captured.err
    assert "Traceback" not in captured.err


def test_llm_mode_requires_a_model(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("ENERGY_ADVISOR_MODEL", raising=False)
    code = main(["analyze", "--demo"])
    captured = capsys.readouterr()
    assert code != 0
    assert "model" in captured.err.lower()
    assert "Traceback" not in captured.err


def test_invalid_config_path_exits_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.yaml"
    code = main(["analyze", "--demo", "--no-llm", "--config", str(missing)])
    captured = capsys.readouterr()
    assert code != 0
    assert "not found" in captured.err
    assert "Traceback" not in captured.err


def test_invalid_config_contents_exit_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("entities: []\n", encoding="utf-8")
    code = main(["analyze", "--demo", "--no-llm", "--config", str(path)])
    captured = capsys.readouterr()
    assert code != 0
    assert "invalid config" in captured.err
    assert "Traceback" not in captured.err


def test_json_preserves_exact_decimal_strings(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--format", "json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    cost = payload["metrics"]["total_cost_eur"]
    assert isinstance(cost, str)
    Decimal(cost)
    metrics = _demo_deps().period_metrics()
    assert cost == format(metrics.total_cost_eur, "f")


def test_markdown_sensor_health_uses_list_items(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--format", "markdown"])
    captured = capsys.readouterr()
    assert code == 0
    assert "- **Missing import hours:** 4" in captured.out
    assert "- **Unavailable sensors:**" in captured.out
    assert "  - `sensor.battery_soc` (unavailable)" in captured.out
    assert "- **Data gaps:**" in captured.out


def test_data_gap_without_entity_id_omits_a_fake_entity() -> None:
    report = _honest_report()
    report = report.model_copy(
        update={
            "data_gaps": [
                DataGap(
                    entity_id=None,
                    description="Import hours are missing",
                    impact="Totals are partial.",
                )
            ]
        }
    )
    markdown = format_energy_report(report, output_format="markdown")
    text = format_energy_report(report, output_format="text")
    assert "- Import hours are missing (Totals are partial.)" in markdown
    assert "`None`" not in markdown
    assert "- Import hours are missing (Totals are partial.)" in text
    assert "None:" not in text


def test_no_llm_rejects_model_and_timeout(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--model", "ollama:llama3.2"])
    captured = capsys.readouterr()
    assert code != 0
    assert "--no-llm" in captured.err
    assert "--model" in captured.err
    assert "Traceback" not in captured.err

    code = main(["analyze", "--demo", "--no-llm", "--timeout", "12"])
    captured = capsys.readouterr()
    assert code != 0
    assert "--timeout" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("timeout", ["0", "nan", "inf", "-1"])
def test_invalid_timeout_is_rejected(timeout: str, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--model", "ollama:llama3.2", "--timeout", timeout])
    captured = capsys.readouterr()
    assert code != 0
    assert "Traceback" not in captured.err


def test_invalid_timezone_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--no-llm", "--timezone", "Not/AZone"])
    captured = capsys.readouterr()
    assert code != 0
    assert "timezone" in captured.err.lower()
    assert "Traceback" not in captured.err


def test_secret_values_are_redacted_from_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    token = "ha-live-token-value"
    api_key = "sk-openai-secret-value"
    supervisor = "supervisor-secret-token-value"
    monkeypatch.setenv("HA_TOKEN", token)
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setenv("SUPERVISOR_TOKEN", supervisor)

    def boom(*_args: object, **_kwargs: object) -> EnergyReport:
        raise ValueError(f"provider rejected {token} and {api_key} and {supervisor}")

    monkeypatch.setattr("energy_advisor.cli.run_analysis_sync", boom)
    code = main(["analyze", "--demo", "--model", "openai:gpt-4o-mini"])
    captured = capsys.readouterr()
    assert code != 0
    assert token not in captured.err
    assert api_key not in captured.err
    assert supervisor not in captured.err
    assert "[REDACTED]" in captured.err
    assert "Traceback" not in captured.err


def test_llm_runtime_error_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*_args: object, **_kwargs: object) -> EnergyReport:
        raise UnexpectedModelBehavior("output retries exhausted")

    monkeypatch.setattr("energy_advisor.cli.run_analysis_sync", boom)
    code = main(["analyze", "--demo", "--model", "ollama:llama3.2"])
    captured = capsys.readouterr()
    assert code != 0
    assert "output retries exhausted" in captured.err
    assert "Traceback" not in captured.err


def test_live_home_assistant_path_uses_the_client(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/states/"):
            entity_id = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    "entity_id": entity_id,
                    "state": "10.0",
                    "last_updated": "2026-06-22T00:00:00+00:00",
                    "attributes": {"unit_of_measurement": "kWh"},
                },
            )
        if request.url.path.startswith("/api/history/period/"):
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected path {request.url.path}")

    client = HomeAssistantClient(
        "http://ha.local:8123",
        "test-token",
        httpx.MockTransport(handler),
    )
    monkeypatch.setattr(HomeAssistantClient, "from_env", classmethod(lambda cls: client))
    code = main(
        [
            "analyze",
            "--config",
            str(EXAMPLE),
            "--no-llm",
            "--days",
            "1",
            "--timezone",
            "Europe/Madrid",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["mode"] == "deterministic"
    assert payload["metrics"]["missing_import_hours"] == 24
    assert "test-token" not in captured.out
    assert "test-token" not in captured.err


def test_discover_prints_yaml_without_the_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
    from energy_advisor.discovery import DiscoveryResult

    token = "ha-live-token-value"
    monkeypatch.setenv("HA_TOKEN", token)
    config = AdvisorConfig(
        entities=EntityMapping(grid_import="sensor.grid_import_kwh"),
        tariff=TariffConfig(kind="sensor", import_price_entity="sensor.electricity_price"),
    )
    result = DiscoveryResult(
        config=config,
        warnings=("using first grid meter",),
        notes=("no EV charger mapped",),
        yaml_text="entities:\n  grid_import: sensor.grid_import_kwh\n",
    )
    monkeypatch.setattr("energy_advisor.cli.discover_from_env", lambda: result)

    code = main(["discover"])
    captured = capsys.readouterr()
    assert code == 0
    assert "grid_import: sensor.grid_import_kwh" in captured.out
    assert token not in captured.out
    assert token not in captured.err
    assert "warning: using first grid meter" in captured.err


def test_auto_discover_runs_live_analysis(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
    from energy_advisor.discovery import DiscoveryResult

    config = AdvisorConfig(
        entities=EntityMapping(grid_import="sensor.grid_import_kwh"),
        tariff=TariffConfig(
            kind="sensor",
            import_price_entity="sensor.electricity_price",
            export_compensation_eur_per_kwh=0.05,
        ),
    )
    monkeypatch.setattr(
        "energy_advisor.cli.discover_from_env",
        lambda: DiscoveryResult(config=config, yaml_text="unused"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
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
            entity_filter = request.url.params.get("filter_entity_id", "")
            if "price" in entity_filter:
                return httpx.Response(
                    200,
                    json=[
                        [
                            {
                                "entity_id": "sensor.electricity_price",
                                "state": "0.18",
                                "last_updated": "2026-06-21T00:00:00+02:00",
                                "attributes": {"unit_of_measurement": "EUR/kWh"},
                            }
                        ]
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected path {request.url.path}")

    client = HomeAssistantClient(
        "http://ha.local:8123",
        "test-token",
        httpx.MockTransport(handler),
    )
    monkeypatch.setattr(HomeAssistantClient, "from_env", classmethod(lambda cls: client))
    code = main(
        [
            "analyze",
            "--auto-discover",
            "--no-llm",
            "--days",
            "1",
            "--timezone",
            "Europe/Madrid",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["mode"] == "deterministic"
    assert payload["metrics"]["missing_import_hours"] == 24
    assert "test-token" not in captured.out
    assert "test-token" not in captured.err


def test_auto_discover_override_notes_name_the_sensors_in_use(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
    from energy_advisor.discovery import DiscoveryResult

    config = AdvisorConfig(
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
    )
    monkeypatch.setattr(
        "energy_advisor.cli.discover_from_env",
        lambda: DiscoveryResult(
            config=config,
            yaml_text="unused",
            notes=(
                "Auto-detected battery charge percent sensor: sensor.batteries_state_of_charge.",
                "Multiple EV charger energy meters were found: "
                "sensor.scharger_total_energy, sensor.wallbox_added_energy. "
                "Set ev_charger_entity in Add-on Options to the meter you want. "
                "Auto-discovery stays on.",
            ),
        ),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/states/"):
            entity_id = request.url.path.rsplit("/", 1)[-1]
            unit = "EUR/kWh" if "price" in entity_id else ("%" if "soc" in entity_id else "kWh")
            state = "0.18" if "price" in entity_id else ("55" if "soc" in entity_id else "10.0")
            return httpx.Response(
                200,
                json={
                    "entity_id": entity_id,
                    "state": state,
                    "last_updated": "2026-06-22T00:00:00+00:00",
                    "attributes": {"unit_of_measurement": unit},
                },
            )
        if request.url.path.startswith("/api/history/period/"):
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected path {request.url.path}")

    client = HomeAssistantClient(
        "http://ha.local:8123",
        "test-token",
        httpx.MockTransport(handler),
    )
    monkeypatch.setattr(HomeAssistantClient, "from_env", classmethod(lambda cls: client))
    code = main(
        [
            "analyze",
            "--auto-discover",
            "--no-llm",
            "--days",
            "1",
            "--timezone",
            "Europe/Madrid",
            "--battery-soc-entity",
            "sensor.manual_battery_soc",
            "--ev-charger-entity",
            "sensor.manual_ev_kwh",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "Battery charge percent is taken from sensor.manual_battery_soc." in captured.err
    assert "EV charger energy meter is taken from sensor.manual_ev_kwh." in captured.err
    assert "Auto-detected battery charge percent sensor" not in captured.err
    assert "Multiple EV charger energy meters were found" not in captured.err
    assert "sensor.batteries_state_of_charge" not in captured.err
    assert "sensor.scharger_total_energy" not in captured.err


def test_sensor_tariff_live_path_records_missing_prices(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "sensor.yaml"
    path.write_text(
        """
entities:
  grid_import: sensor.grid_import_kwh
tariff:
  kind: sensor
  import_price_entity: sensor.electricity_price
""",
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/states/"):
            entity_id = request.url.path.rsplit("/", 1)[-1]
            state = "unavailable" if "price" in entity_id else "10.0"
            unit = "EUR/kWh" if "price" in entity_id else "kWh"
            return httpx.Response(
                200,
                json={
                    "entity_id": entity_id,
                    "state": state,
                    "last_updated": "2026-06-22T00:00:00+00:00",
                    "attributes": {"unit_of_measurement": unit},
                },
            )
        if request.url.path.startswith("/api/history/period/"):
            entity_filter = request.url.params.get("filter_entity_id", "")
            if entity_filter == "sensor.grid_import_kwh":
                return httpx.Response(
                    200,
                    json=[
                        [
                            {
                                "entity_id": "sensor.grid_import_kwh",
                                "state": "1",
                                "last_updated": "2026-06-21T00:00:00+02:00",
                                "attributes": {"unit_of_measurement": "kWh"},
                            },
                            {
                                "entity_id": "sensor.grid_import_kwh",
                                "state": "2",
                                "last_updated": "2026-06-21T01:00:00+02:00",
                                "attributes": {"unit_of_measurement": "kWh"},
                            },
                        ]
                    ],
                )
            return httpx.Response(200, json=[])
        raise AssertionError(f"unexpected path {request.url.path}")

    client = HomeAssistantClient(
        "http://ha.local:8123",
        "test-token",
        httpx.MockTransport(handler),
    )
    monkeypatch.setattr(HomeAssistantClient, "from_env", classmethod(lambda cls: client))
    code = main(
        [
            "analyze",
            "--config",
            str(path),
            "--no-llm",
            "--days",
            "1",
            "--timezone",
            "Europe/Madrid",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert Decimal(payload["metrics"]["import_cost_eur"]) == 0
    assert payload["metrics"]["missing_price_hours"] == 24
    assert payload["sensor_health"]["missing_price_hours"] == 24
    codes = {finding["code"] for finding in payload["findings"]}
    assert "price_data_gaps" in codes
    assert "test-token" not in captured.out


def test_auto_discover_rejects_demo(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["analyze", "--demo", "--auto-discover", "--no-llm"])
    captured = capsys.readouterr()
    assert code != 0
    assert "--auto-discover" in captured.err
    assert "Traceback" not in captured.err


def test_analyze_parser_defaults_and_overrides() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["analyze", "--demo"])
    assert defaults.config is None
    assert defaults.demo is True
    assert defaults.auto_discover is False
    assert defaults.days == 7
    assert defaults.no_llm is False
    assert defaults.model is None
    assert defaults.language == "en"
    assert defaults.timezone is None
    assert defaults.timeout is None
    assert defaults.output_format == "markdown"

    custom = parser.parse_args(
        [
            "analyze",
            "--config",
            str(EXAMPLE),
            "--days",
            "3",
            "--no-llm",
            "--language",
            "es",
            "--timezone",
            "Europe/Madrid",
            "--format",
            "json",
        ]
    )
    assert custom.config == EXAMPLE
    assert custom.demo is False
    assert custom.days == 3
    assert custom.no_llm is True
    assert custom.language == "es"
    assert custom.timezone == "Europe/Madrid"
    assert custom.output_format == "json"


@pytest.mark.parametrize("command", ["analyze", "serve"])
def test_shared_run_flags_parse_on_analyze_and_serve(command: str) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            command,
            "--auto-discover",
            "--model",
            "ollama:llama3.2",
            "--language",
            "es",
            "--timezone",
            "Europe/Madrid",
            "--timeout",
            "12.5",
        ]
    )
    assert args.config is None
    assert args.demo is False
    assert args.auto_discover is True
    assert args.model == "ollama:llama3.2"
    assert args.language == "es"
    assert args.timezone == "Europe/Madrid"
    assert args.timeout == 12.5
    assert args.no_llm is False


def test_analyze_and_serve_help_keep_distinct_no_llm_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["analyze", "--help"]) == 0
    analyze_help = capsys.readouterr().out
    assert "Print engine metrics, findings, and sensor health. No" in analyze_help
    assert "model or API key." in analyze_help
    assert "Start in deterministic mode." not in analyze_help

    assert main(["serve", "--help"]) == 0
    serve_help = capsys.readouterr().out
    assert "Start in deterministic mode. The UI can still request" in serve_help
    assert "the advisor later." in serve_help
    assert "Print engine metrics, findings, and sensor health." not in serve_help


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["analyze"],
            "missing --config: pass a YAML path, use --demo, or use --auto-discover",
        ),
        (
            ["serve"],
            "missing --config: pass a YAML path, use --demo, or use --auto-discover",
        ),
        (
            ["analyze", "--demo", "--auto-discover", "--no-llm"],
            "--demo cannot be combined with --auto-discover",
        ),
        (
            ["serve", "--demo", "--auto-discover"],
            "--demo cannot be combined with --auto-discover",
        ),
        (
            ["analyze", "--config", str(EXAMPLE), "--auto-discover", "--no-llm"],
            "--config cannot be combined with --auto-discover",
        ),
        (
            ["serve", "--config", str(EXAMPLE), "--auto-discover"],
            "--config cannot be combined with --auto-discover",
        ),
    ],
)
def test_analyze_and_serve_reject_invalid_source_flags(
    argv: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(argv)
    captured = capsys.readouterr()
    assert code != 0
    assert message in captured.err
    assert captured.out == ""
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("command", ["analyze", "serve"])
def test_shared_language_and_timeout_choices_are_rejected(
    command: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    language_code = main([command, "--demo", "--language", "fr"])
    language_err = capsys.readouterr().err
    assert language_code != 0
    assert "invalid choice: 'fr'" in language_err
    assert "Traceback" not in language_err

    timeout_code = main([command, "--demo", "--timeout", "0"])
    timeout_err = capsys.readouterr().err
    assert timeout_code != 0
    assert "must be a finite number greater than 0" in timeout_err
    assert "Traceback" not in timeout_err


def test_serve_rejects_demo_with_events_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list[object] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **_kwargs: started.append(app))
    events_db = tmp_path / "events.db"

    code = main(["serve", "--demo", "--events-db", str(events_db)])

    captured = capsys.readouterr()
    assert code != 0
    assert "--demo cannot be combined with --events-db" in captured.err
    assert "Traceback" not in captured.err
    assert started == []
    assert not events_db.exists()
    with pytest.raises(ValueError, match="--events-db"):
        create_app(ServeSettings(demo=True, events_db=events_db))


def test_serve_passes_apply_flag_and_events_db_to_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[ServeSettings] = []

    def fake_run(settings: ServeSettings, *, host: str, port: int) -> None:
        seen.append(settings)

    monkeypatch.setattr("energy_advisor.web.app.run_server", fake_run)
    monkeypatch.setenv("HA_URL", "http://homeassistant.test:8123")
    monkeypatch.setenv("HA_TOKEN", "test-token")
    events_db = tmp_path / "events.db"

    assert main(["serve", "--demo"]) == 0
    assert (
        main(
            [
                "serve",
                "--auto-discover",
                "--allow-automation-apply",
                "--protected-entity=switch.*pump*",
                "--protected-entity=climate.nursery",
                "--write-client=172.30.32.2",
                "--write-client",
                "192.0.2.10",
                "--events-db",
                str(events_db),
            ]
        )
        == 0
    )

    default, custom = seen
    assert default.allow_automation_apply is False
    assert default.events_db is None
    assert default.related_factory is None
    assert custom.allow_automation_apply is True
    assert default.protected_entities == ()
    assert custom.protected_entities == ("switch.*pump*", "climate.nursery")
    assert custom.events_db == events_db
    loopback = {"127.0.0.1", "::1"}
    assert default.write_clients == loopback
    assert custom.write_clients == loopback | {"172.30.32.2", "192.0.2.10"}
