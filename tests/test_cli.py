"""CLI, formatters, and expected user-error handling. No live model calls."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pydantic_ai.models as pydantic_models
import pytest
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from energy_advisor.agent.deps import AdvisorDeps, FindingView, PeriodMetrics, SensorHealth
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.cli import main
from energy_advisor.config import AdvisorConfig
from energy_advisor.demo_data import DemoDataSource, demo_advisor_config
from energy_advisor.formatters import format_eur, format_kwh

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


def _tool_returns(messages: list[ModelMessage]) -> dict[str, object]:
    found: dict[str, object] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name != "final_result":
                found[part.tool_name] = part.content
    return found


def _offline_model() -> FunctionModel:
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
        lambda model_name=None, timeout=None: _offline_model(),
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
    code = main(["analyze", "--config", str(EXAMPLE), "--no-llm"])
    captured = capsys.readouterr()
    assert code != 0
    assert "HA_URL" in captured.err
    assert "HA_TOKEN" in captured.err
    assert "Traceback" not in captured.err
    assert "secret" not in captured.err.lower()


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
