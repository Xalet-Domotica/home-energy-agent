"""Offline advisor tests. TestModel and FunctionModel make no network calls."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pydantic_ai.models as pydantic_models
import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart, capture_run_messages
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from energy_advisor.agent.advisor import (
    _check_savings,
    energy_advisor_agent,
    run_analysis,
    run_analysis_sync,
)
from energy_advisor.agent.deps import AdvisorDeps, FindingView, PeriodMetrics, _cover_window
from energy_advisor.agent.llm import (
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_OLLAMA_BASE_URL,
    resolve_model,
)
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.agent.qa import run_followup_sync
from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig, TariffPeriod
from energy_advisor.demo_data import DEMO_END, DEMO_ENTITIES, DEMO_START, DemoDataSource
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_client import EntityStatus

pydantic_models.ALLOW_MODEL_REQUESTS = False


def _spain_config() -> AdvisorConfig:
    def period(start: int, end: int, rate: float) -> TariffPeriod:
        return TariffPeriod(start_hour=start, end_hour=end, import_rate_eur_per_kwh=rate)

    return AdvisorConfig(
        entities=DEMO_ENTITIES,
        tariff=TariffConfig(
            kind="tou",
            periods=[
                period(0, 7, 0.08),
                period(8, 9, 0.12),
                period(10, 13, 0.18),
                period(14, 17, 0.12),
                period(18, 21, 0.18),
                period(22, 23, 0.12),
            ],
            export_compensation_eur_per_kwh=0.05,
        ),
    )


def _demo_deps() -> AdvisorDeps:
    return AdvisorDeps(config=_spain_config(), data_source=DemoDataSource(), days=7)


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


def _tool_names(messages: list[ModelMessage]) -> list[str]:
    names: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name != "final_result":
                names.append(part.tool_name)
    return names


class CountingSource(DemoDataSource):
    """Demo source that counts fetches so cache tests can see them."""

    def __init__(self) -> None:
        self.hourly_calls = 0
        self.status_calls = 0

    def fetch_hourly_points(
        self,
        start: datetime,
        end: datetime,
        entities: EntityMapping,
    ) -> list[HourlyEnergyPoint]:
        self.hourly_calls += 1
        return super().fetch_hourly_points(start, end, entities)

    def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
        self.status_calls += 1
        return super().fetch_entity_statuses(entities)


def test_happy_path_on_demo_data_calls_tools_and_returns_a_valid_report() -> None:
    deps = _demo_deps()
    expected = _honest_report(deps)
    model = TestModel(custom_output_args=expected.model_dump(mode="json"))

    with capture_run_messages() as messages:
        report = run_analysis_sync(_spain_config(), DemoDataSource(), model=model)

    assert isinstance(report, EnergyReport)
    assert report.period_days == 7
    assert report.total_cost_eur == Decimal("5.012")
    assert report.total_import_kwh == Decimal("59.9")
    assert report.total_export_kwh == Decimal("63.0")
    assert report.self_consumption_pct == Decimal("65.1163")
    assert report.data_gaps
    assert {item.finding_type for item in report.recommendations} >= {
        "high_overnight_baseload",
        "ev_charging_expensive_hours",
        "ev_charging_vs_surplus",
    }
    savings = {
        item.finding_type: item.estimated_savings_eur for item in report.recommendations
    }
    assert savings["high_overnight_baseload"] == Decimal("0.192")
    assert savings["ev_charging_expensive_hours"] == Decimal("0.9")
    assert savings["ev_charging_vs_surplus"] == Decimal("1.17")
    assert set(_tool_names(messages)) == {
        "get_tariff_and_setup",
        "get_period_metrics",
        "get_detected_findings",
        "get_sensor_health",
    }


def test_advisor_deps_queries_the_data_source_once_per_run() -> None:
    source = CountingSource()
    expected = _honest_report()
    model = TestModel(custom_output_args=expected.model_dump(mode="json"))

    report = run_analysis_sync(_spain_config(), source, model=model)

    assert report.total_cost_eur == Decimal("5.012")
    assert source.hourly_calls == 1
    assert source.status_calls == 1


def test_output_validator_retries_hallucinated_cost_and_inflated_savings() -> None:
    honest = _honest_report()
    hallucinated = honest.model_copy(update={"total_cost_eur": Decimal("99.99")})
    inflated_recs = [
        recommendation.model_copy(update={"estimated_savings_eur": Decimal("50")})
        if recommendation.finding_type == "ev_charging_vs_surplus"
        else recommendation
        for recommendation in honest.recommendations
    ]
    inflated = honest.model_copy(update={"recommendations": inflated_recs})
    attempts = {"count": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            payload = hallucinated
        elif attempts["count"] == 2:
            payload = inflated
        else:
            payload = honest
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, payload.model_dump(mode="json"))])

    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=FunctionModel(script))

    assert attempts["count"] == 3
    assert report.total_cost_eur == honest.total_cost_eur
    surplus = next(
        item for item in report.recommendations if item.finding_type == "ev_charging_vs_surplus"
    )
    assert surplus.estimated_savings_eur == Decimal("1.17")


def test_output_validator_retries_empty_data_gaps_when_health_is_incomplete() -> None:
    honest = _honest_report()
    empty_gaps = honest.model_copy(update={"data_gaps": []})
    attempts = {"count": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        payload = empty_gaps if attempts["count"] == 1 else honest
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, payload.model_dump(mode="json"))])

    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=FunctionModel(script))

    assert attempts["count"] == 2
    assert report.data_gaps
    entity_ids = {gap.entity_id for gap in report.data_gaps}
    assert "sensor.battery_soc" in entity_ids
    assert "sensor.grid_import_kwh" in entity_ids


def test_resolve_model_passes_through_a_test_model() -> None:
    model = TestModel()
    assert resolve_model(model) is model
    assert isinstance(resolve_model(model), Model)


def test_resolve_model_ollama_uses_default_and_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    default_model = resolve_model("ollama:llama3.2")
    assert default_model.model_name == "llama3.2"
    assert str(default_model.base_url).rstrip("/") == DEFAULT_OLLAMA_BASE_URL

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.local:11434/v1")
    custom_model = resolve_model("ollama:qwen2.5")
    assert custom_model.model_name == "qwen2.5"
    assert str(custom_model.base_url).rstrip("/") == "http://ollama.local:11434/v1"


def test_resolve_model_openai_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        resolve_model("openai:gpt-4o-mini")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    model = resolve_model("openai:gpt-4o-mini")
    assert model.model_name == "gpt-4o-mini"


def test_resolve_model_anthropic_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        resolve_model("anthropic:claude-sonnet-4-5")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")
    model = resolve_model("anthropic:claude-sonnet-4-5")
    assert model.model_name == "claude-sonnet-4-5"


def test_resolve_model_rejects_an_invalid_prefix_and_a_missing_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENERGY_ADVISOR_MODEL", raising=False)
    with pytest.raises(ValueError, match="unsupported provider prefix"):
        resolve_model("gemini:flash")
    with pytest.raises(ValueError, match="missing model name"):
        resolve_model(None)
    with pytest.raises(ValueError, match="missing model name"):
        resolve_model("   ")


def test_resolve_model_reads_energy_advisor_model_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    model = resolve_model()
    assert model.model_name == "llama3.2"


def _provider_timeout_seconds(model: Model) -> float:
    timeout = model.client.timeout
    read = getattr(timeout, "read", timeout)
    assert read is not None
    return float(read)


def test_resolve_model_applies_the_default_http_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENERGY_ADVISOR_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")

    for name in ("ollama:llama3.2", "openai:gpt-4o-mini", "anthropic:claude-sonnet-4-5"):
        model = resolve_model(name)
        assert _provider_timeout_seconds(model) == DEFAULT_LLM_TIMEOUT_SECONDS
        assert model.client.max_retries == 2


def test_resolve_model_reads_timeout_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENERGY_ADVISOR_TIMEOUT_SECONDS", "15.5")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    model = resolve_model("ollama:llama3.2")
    assert _provider_timeout_seconds(model) == 15.5


def test_resolve_model_timeout_argument_overrides_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENERGY_ADVISOR_TIMEOUT_SECONDS", "15")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    model = resolve_model("openai:gpt-4o-mini", timeout=9)
    assert _provider_timeout_seconds(model) == 9.0


@pytest.mark.parametrize(
    "timeout",
    ["abc", "0", "-5", "nan", "inf", 0, -1, True],
)
def test_resolve_model_rejects_an_invalid_timeout(
    timeout: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENERGY_ADVISOR_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="timeout"):
        resolve_model("ollama:llama3.2", timeout=timeout)  # type: ignore[arg-type]


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf"])
def test_resolve_model_rejects_an_invalid_timeout_environment_value(
    raw: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENERGY_ADVISOR_TIMEOUT_SECONDS", raw)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="ENERGY_ADVISOR_TIMEOUT_SECONDS"):
        resolve_model("ollama:llama3.2")


def test_run_analysis_async_entrypoint_uses_the_demo_window() -> None:
    expected = _honest_report()
    model = TestModel(custom_output_args=expected.model_dump(mode="json"))
    report = asyncio.run(run_analysis(_spain_config(), DemoDataSource(), model=model))
    start, end = _demo_deps().window()
    assert start == DEMO_START
    assert end == DEMO_END
    assert report.total_import_kwh == Decimal("59.9")


def test_advisor_agent_is_typed_for_deps_and_report() -> None:
    assert energy_advisor_agent.deps_type is AdvisorDeps
    assert energy_advisor_agent.output_type is EnergyReport


def test_output_validator_retries_wrong_period_and_invented_self_consumption() -> None:
    honest = _honest_report()
    wrong_period = honest.model_copy(update={"period_days": 1})
    invented_ratio = honest.model_copy(update={"self_consumption_pct": Decimal("100")})
    attempts = {"count": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            payload = wrong_period
        elif attempts["count"] == 2:
            payload = invented_ratio
        else:
            payload = honest
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, payload.model_dump(mode="json"))])

    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=FunctionModel(script))

    assert attempts["count"] == 3
    assert report.period_days == 7
    assert report.self_consumption_pct == honest.self_consumption_pct


def test_output_validator_retries_savings_without_a_matching_finding() -> None:
    honest = _honest_report()
    invented = honest.model_copy(
        update={
            "recommendations": [
                *honest.recommendations,
                Recommendation(
                    finding_type="replace_boiler",
                    title="Replace the boiler",
                    action="Install a heat pump.",
                    estimated_savings_eur=Decimal("1.00"),
                    confidence="low",
                    evidence="No detector reported this.",
                ),
            ]
        }
    )
    attempts = {"count": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        payload = invented if attempts["count"] == 1 else honest
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, payload.model_dump(mode="json"))])

    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=FunctionModel(script))

    assert attempts["count"] == 2
    assert all(item.finding_type != "replace_boiler" for item in report.recommendations)


def test_live_window_end_is_timezone_aware() -> None:
    class LiveSource:
        def fetch_hourly_points(
            self,
            start: datetime,
            end: datetime,
            entities: EntityMapping,
        ) -> list[HourlyEnergyPoint]:
            del start, end, entities
            return []

        def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
            del entities
            return {}

    deps = AdvisorDeps(config=_spain_config(), data_source=LiveSource(), days=1)
    start, end = deps.window()
    assert start.tzinfo is not None
    assert end.tzinfo is not None
    demo_start, demo_end = _demo_deps().window()
    assert demo_start.tzinfo is None
    assert demo_end.tzinfo is None


def test_live_window_timezone_keeps_daylight_saving_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Europe/Madrid")

    class LiveSource:
        def fetch_hourly_points(
            self,
            start: datetime,
            end: datetime,
            entities: EntityMapping,
        ) -> list[HourlyEnergyPoint]:
            del start, end, entities
            return []

        def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
            del entities
            return {}

    _start, end = AdvisorDeps(config=_spain_config(), data_source=LiveSource(), days=1).window()
    assert isinstance(end.tzinfo, ZoneInfo)
    winter = datetime(2026, 1, 15, 12, tzinfo=end.tzinfo)
    summer = datetime(2026, 7, 15, 12, tzinfo=end.tzinfo)
    assert winter.utcoffset() != summer.utcoffset()


def test_live_window_uses_the_tariff_timezone_not_the_host_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.delenv("ENERGY_ADVISOR_TIMEZONE", raising=False)

    class LiveSource:
        def fetch_hourly_points(
            self,
            start: datetime,
            end: datetime,
            entities: EntityMapping,
        ) -> list[HourlyEnergyPoint]:
            del start, end, entities
            return []

        def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
            del entities
            return {}

    _start, end = AdvisorDeps(
        config=_spain_config(),
        data_source=LiveSource(),
        days=1,
        timezone="Europe/Madrid",
    ).window()
    assert isinstance(end.tzinfo, ZoneInfo)
    assert end.tzinfo.key == "Europe/Madrid"
    winter = datetime(2026, 1, 15, 12, tzinfo=end.tzinfo)
    summer = datetime(2026, 7, 15, 12, tzinfo=end.tzinfo)
    assert winter.utcoffset() != summer.utcoffset()

    monkeypatch.setenv("ENERGY_ADVISOR_TIMEZONE", "Europe/Madrid")
    _start, env_end = AdvisorDeps(
        config=_spain_config(), data_source=LiveSource(), days=1
    ).window()
    assert isinstance(env_end.tzinfo, ZoneInfo)
    assert env_end.tzinfo.key == "Europe/Madrid"

    with pytest.raises(ValueError, match="unknown timezone"):
        AdvisorDeps(
            config=_spain_config(),
            data_source=LiveSource(),
            timezone="Not/AZone",
        )


def test_recommendation_savings_must_match_one_specific_finding() -> None:
    findings = [
        FindingView(
            code="high_overnight_baseload",
            severity="warning",
            title="Overnight baseload spiked on 2026-06-18",
            evidence={"date": "2026-06-18"},
            estimated_impact_eur=Decimal("0.30"),
        ),
        FindingView(
            code="high_overnight_baseload",
            severity="warning",
            title="Overnight baseload spiked on 2026-06-19",
            evidence={"date": "2026-06-19"},
            estimated_impact_eur=Decimal("0.80"),
        ),
    ]
    honest = _honest_report()
    borrowed = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="high_overnight_baseload",
                    title="Overnight baseload spiked on 2026-06-18",
                    action="Check the overnight load.",
                    estimated_savings_eur=Decimal("0.80"),
                    confidence="medium",
                    evidence="The 18 June night.",
                )
            ]
        }
    )
    with pytest.raises(Exception, match="0.80"):
        _check_savings(borrowed, findings)

    matched = borrowed.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="high_overnight_baseload",
                    title="Overnight baseload spiked on 2026-06-18",
                    action="Check the overnight load.",
                    estimated_savings_eur=Decimal("0.30"),
                    confidence="medium",
                    evidence="The 18 June night.",
                )
            ]
        }
    )
    _check_savings(matched, findings)


def test_recommendation_savings_must_equal_the_matched_finding() -> None:
    findings = [
        FindingView(
            code="ev_charging_vs_surplus",
            severity="info",
            title="EV charging could have used exported solar",
            evidence={"matched_kwh": 9},
            estimated_impact_eur=Decimal("1.17"),
        )
    ]
    honest = _honest_report()
    drifted = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="ev_charging_vs_surplus",
                    title="Shift EV charging onto exported solar",
                    action="Charge from surplus.",
                    estimated_savings_eur=Decimal("1.18"),
                    confidence="medium",
                    evidence="Matched export.",
                )
            ]
        }
    )
    with pytest.raises(Exception, match="1.17"):
        _check_savings(drifted, findings)


def test_recommendation_must_match_a_finding_even_without_savings() -> None:
    honest = _honest_report()
    invented = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="replace_boiler",
                    title="Replace the boiler",
                    action="Install a heat pump.",
                    estimated_savings_eur=None,
                    confidence="low",
                    evidence="No detector reported this.",
                )
            ]
        }
    )
    with pytest.raises(Exception, match="replace_boiler"):
        _check_savings(invented, _demo_deps().findings())


def _sensor_finding(entity_id: str) -> FindingView:
    return FindingView(
        code="sensor_unavailable",
        severity="warning",
        title=f"{entity_id} is unavailable",
        evidence={"entity_id": entity_id, "state": "unavailable"},
        estimated_impact_eur=None,
    )


def _sensor_recommendation(entity_id: str) -> Recommendation:
    return Recommendation(
        finding_type="sensor_unavailable",
        title=f"{entity_id} is unavailable",
        action="Restore the sensor.",
        estimated_savings_eur=None,
        confidence="medium",
        evidence=entity_id,
    )


def test_sensor_recommendation_matches_a_complete_entity_id() -> None:
    honest = _honest_report()
    both = [_sensor_finding("sensor.battery"), _sensor_finding("sensor.battery_soc")]
    cited_longer = honest.model_copy(
        update={"recommendations": [_sensor_recommendation("sensor.battery_soc")]}
    )
    _check_savings(cited_longer, both)

    only_short = [_sensor_finding("sensor.battery")]
    cited_wrong_longer = honest.model_copy(
        update={"recommendations": [_sensor_recommendation("sensor.battery_soc")]}
    )
    with pytest.raises(Exception, match="sensor_unavailable"):
        _check_savings(cited_wrong_longer, only_short)

    continued = honest.model_copy(
        update={"recommendations": [_sensor_recommendation("sensor.battery_soc_extra")]}
    )
    with pytest.raises(Exception, match="sensor_unavailable"):
        _check_savings(continued, [_sensor_finding("sensor.battery_soc")])


def test_citation_allows_a_sentence_ending_period() -> None:
    honest = _honest_report()
    sensor = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="sensor_unavailable",
                    title="Restore the battery sensor.",
                    action="Check Home Assistant.",
                    estimated_savings_eur=None,
                    confidence="medium",
                    evidence="Restore sensor.battery_soc.",
                )
            ]
        }
    )
    _check_savings(sensor, [_sensor_finding("sensor.battery_soc")])

    dated = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="high_overnight_baseload",
                    title="Check the overnight load.",
                    action="Look at the meter.",
                    estimated_savings_eur=Decimal("0.30"),
                    confidence="medium",
                    evidence="The spike was on 2026-06-18.",
                )
            ]
        }
    )
    _check_savings(
        dated,
        [
            FindingView(
                code="high_overnight_baseload",
                severity="warning",
                title="Overnight baseload spiked on 2026-06-18",
                evidence={"date": "2026-06-18"},
                estimated_impact_eur=Decimal("0.30"),
            )
        ],
    )


def test_recommendation_cannot_cite_two_finding_dates() -> None:
    findings = [
        FindingView(
            code="high_overnight_baseload",
            severity="warning",
            title="Overnight baseload spiked on 2026-06-18",
            evidence={"date": "2026-06-18"},
            estimated_impact_eur=Decimal("0.30"),
        ),
        FindingView(
            code="high_overnight_baseload",
            severity="warning",
            title="Overnight baseload spiked on 2026-06-19",
            evidence={"date": "2026-06-19"},
            estimated_impact_eur=Decimal("0.80"),
        ),
    ]
    honest = _honest_report()
    mixed = honest.model_copy(
        update={
            "recommendations": [
                Recommendation(
                    finding_type="high_overnight_baseload",
                    title="Spikes on 2026-06-18 and 2026-06-19",
                    action="Check the overnight load.",
                    estimated_savings_eur=Decimal("0.80"),
                    confidence="medium",
                    evidence="See 2026-06-18 and 2026-06-19.",
                )
            ]
        }
    )
    with pytest.raises(Exception, match="high_overnight_baseload"):
        _check_savings(mixed, findings)


def test_output_validator_retries_incomplete_data_gap_coverage() -> None:
    honest = _honest_report()
    battery_only = honest.model_copy(
        update={
            "data_gaps": [
                gap for gap in honest.data_gaps if gap.entity_id == "sensor.battery_soc"
            ]
        }
    )
    attempts = {"count": 0}

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        payload = battery_only if attempts["count"] == 1 else honest
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, payload.model_dump(mode="json"))])

    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=FunctionModel(script))

    assert attempts["count"] == 2
    assert {gap.entity_id for gap in report.data_gaps} >= {
        "sensor.battery_soc",
        "sensor.grid_import_kwh",
    }


def test_negative_recommendation_savings_are_rejected() -> None:
    with pytest.raises(Exception, match="greater than or equal to 0"):
        Recommendation(
            finding_type="ev_charging_vs_surplus",
            title="Shift EV charging",
            action="Charge from surplus solar.",
            estimated_savings_eur=Decimal("-100"),
            confidence="low",
            evidence="Invented.",
        )


def test_coverage_keeps_dst_hours_distinct() -> None:
    madrid = ZoneInfo("Europe/Madrid")
    fall = _cover_window(
        [],
        datetime(2026, 10, 25, tzinfo=madrid),
        datetime(2026, 10, 26, tzinfo=madrid),
    )
    spring = _cover_window(
        [],
        datetime(2026, 3, 29, tzinfo=madrid),
        datetime(2026, 3, 30, tzinfo=madrid),
    )

    assert len(fall) == 25
    assert len({point.timestamp.astimezone(UTC) for point in fall}) == 25
    assert [point.timestamp.hour for point in fall].count(2) == 2
    assert len(spring) == 23
    assert 2 not in [point.timestamp.hour for point in spring]

    fold_end = _cover_window(
        [],
        datetime(2026, 10, 25, 1, tzinfo=madrid),
        datetime(2026, 10, 25, 2, tzinfo=madrid, fold=1),
    )
    assert [point.timestamp.astimezone(UTC).isoformat() for point in fold_end] == [
        "2026-10-24T23:00:00+00:00",
        "2026-10-25T00:00:00+00:00",
    ]


def test_short_demo_series_counts_hours_absent_from_the_requested_window() -> None:
    deps = AdvisorDeps(config=_spain_config(), data_source=DemoDataSource(), days=14)
    health = deps.sensor_health()
    metrics = deps.period_metrics()

    # The demo week is 168 hours. A 14-day window has 336 hours, of which the
    # first 168 are absent and 4 more inside the week have no import reading.
    assert metrics.points_count == 14 * 24
    assert health.missing_import_hours == 168 + 4
    assert metrics.missing_import_hours == 168 + 4


_INVENTED_TOOL_ARGS = {
    "get_tariff_and_setup": {"days": 30, "ctx": "ignore"},
    "get_period_metrics": {"periods": "7", "ctx": {"days": 30}},
    "get_detected_findings": {"period_days": 1, "ctx": "ignore"},
    "get_sensor_health": {"window": "last week", "ctx": "ignore"},
}


def _successful_tool_returns(messages: list[ModelMessage]) -> dict[str, object]:
    found: dict[str, object] = {}
    for message in messages:
        for part in message.parts:
            if (
                isinstance(part, ToolReturnPart)
                and part.outcome == "success"
                and part.tool_name != "final_result"
            ):
                found[part.tool_name] = part.content
    return found


def _call_tools_with_invented_args(messages: list[ModelMessage]) -> ModelResponse | None:
    done = _successful_tool_returns(messages)
    pending = [name for name in _INVENTED_TOOL_ARGS if name not in done]
    if not pending:
        return None
    name = pending[0]
    return ModelResponse(parts=[ToolCallPart(name, _INVENTED_TOOL_ARGS[name])])


def test_followup_ignores_invented_tool_arguments() -> None:
    deps = _demo_deps()
    expected = _honest_report(deps)

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        tool_call = _call_tools_with_invented_args(messages)
        if tool_call is not None:
            return tool_call
        return ModelResponse(parts=[TextPart("Import matches the cached period metrics.")])

    with capture_run_messages() as qa_messages:
        reply = run_followup_sync(
            "How much energy was imported?",
            deps=deps,
            report=expected,
            model=FunctionModel(answer),
        )

    qa_metrics = PeriodMetrics.model_validate(
        _successful_tool_returns(qa_messages)["get_period_metrics"]
    )
    assert qa_metrics.period_days == 7
    assert qa_metrics.total_import_kwh == expected.total_import_kwh
    assert reply == "Import matches the cached period metrics."
