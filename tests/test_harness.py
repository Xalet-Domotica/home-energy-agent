"""Output guardrails, retry/fallback, and model-capability selection."""

from __future__ import annotations

from dataclasses import fields
from decimal import Decimal

import pydantic_ai.models as pydantic_models
import pytest
from fastapi.testclient import TestClient
from pydantic_ai import ModelResponse, TextPart, capture_run_messages
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from energy_advisor.agent.advisor import build_engine_report, run_analysis_sync
from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.agent.harness import (
    CORRECTIVE_INSTRUCTION,
    cost_claimed_as_savings,
    deterministic_followup_answer,
    looks_like_structured_output,
    sanitize_plain_prose,
    strip_reasoning,
)
from energy_advisor.agent.llm import ModelCapabilities, model_capabilities, resolve_model
from energy_advisor.agent.qa import run_followup_sync
from energy_advisor.config import AdvisorConfig, TariffConfig, TariffPeriod
from energy_advisor.demo_data import (
    DEMO_ENTITIES,
    DemoDataSource,
    demo_advisor_config,
    demo_entity_registry,
    demo_inventory_states,
)
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES
from energy_advisor.inventory.classifier import classify_states
from energy_advisor.inventory.models import HomeInventory
from energy_advisor.inventory.privacy import sanitize_states
from energy_advisor.web.app import ServeSettings, create_app

pydantic_models.ALLOW_MODEL_REQUESTS = False

_JSON_SUMMARY = '{"summary": "The week cost 5.012 euros."}'
_FENCED_JSON = '```json\n{"summary": "The week cost 5.012 euros."}\n```'
_TOOL_CALL_JSON = '{"name": "get_period_metrics", "arguments": {}}'
_PROSE = "The week cost 5.01 euros and stayed read-only."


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


def _engine_report():
    deps = _demo_deps()
    return build_engine_report(
        deps.period_metrics(),
        deps.findings(),
        deps.sensor_health(),
        language="en",
        grid_import=deps.config.entities.grid_import,
    )


def _scripted_model(
    replies: list[str],
) -> tuple[FunctionModel, list[int], list[str]]:
    calls = [0]
    prompts: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        prompts.extend(_prompt_texts(messages))
        index = min(calls[0], len(replies) - 1)
        calls[0] += 1
        return ModelResponse(parts=[TextPart(replies[index])])

    return FunctionModel(script), calls, prompts


def _prompt_texts(messages: list[ModelMessage]) -> list[str]:
    texts: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                texts.append(str(part.content))
    return texts


@pytest.mark.parametrize(
    "raw",
    [
        _JSON_SUMMARY,
        _FENCED_JSON,
        _TOOL_CALL_JSON,
        '[{"name": "get_sensor_health", "arguments": {}}]',
        '```\n{"summary": "hidden"}\n```',
    ],
)
def test_structured_model_output_is_rejected(raw: str) -> None:
    assert looks_like_structured_output(raw) is True
    assert sanitize_plain_prose(raw) is None


def test_think_blocks_are_stripped_from_plain_prose() -> None:
    raw = "<think>I should invent a total.</think>\nThe week cost 5.012 euros."
    assert strip_reasoning(raw) == "The week cost 5.012 euros."
    assert sanitize_plain_prose(raw) == "The week cost 5.012 euros."
    assert sanitize_plain_prose("<think>only reasoning</think>") is None
    assert sanitize_plain_prose("<think>unclosed reasoning") is None


def test_plain_prose_is_accepted() -> None:
    assert sanitize_plain_prose(_PROSE) == _PROSE
    assert looks_like_structured_output(_PROSE) is False
    note = "[Nota] El consumo nocturno sigue alto."
    assert sanitize_plain_prose(note) == note
    yaml_fence = "Review this sensor.\n```yaml\nentity: sensor.battery_soc\n```"
    assert sanitize_plain_prose(yaml_fence) == yaml_fence


def test_embedded_json_and_json_fences_are_rejected() -> None:
    mixed = 'Here is the summary: {"summary": "The week cost 5.012 euros."}'
    assert looks_like_structured_output(mixed) is True
    assert sanitize_plain_prose(mixed) is None
    tagged = '```json\n{"summary": "hidden"}\n```'
    assert sanitize_plain_prose(tagged) is None


def test_closing_think_tag_keeps_only_the_answer() -> None:
    raw = "I should invent a total.</think>\nThe week cost 5.012 euros."
    assert strip_reasoning(raw) == "The week cost 5.012 euros."
    assert sanitize_plain_prose(raw) == "The week cost 5.012 euros."


@pytest.mark.parametrize("raw", [_JSON_SUMMARY, _FENCED_JSON, _TOOL_CALL_JSON])
def test_run_analysis_retries_structured_output_then_keeps_prose(raw: str) -> None:
    model, calls, prompts = _scripted_model([raw, _PROSE])
    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=model)
    assert calls[0] == 2
    assert report.summary == _PROSE
    assert report.total_cost_eur == Decimal("5.012")
    assert any(CORRECTIVE_INSTRUCTION in text for text in prompts)
    assert "{" not in report.summary


@pytest.mark.parametrize("raw", [_JSON_SUMMARY, _FENCED_JSON, _TOOL_CALL_JSON])
def test_run_analysis_falls_back_when_structured_output_survives_retry(raw: str) -> None:
    expected = _engine_report()
    model, calls, _prompts = _scripted_model([raw, raw])
    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=model)
    assert calls[0] == 2
    assert report == expected
    assert report.summary.startswith("This report covers")
    assert "summary" not in report.summary
    assert "{" not in report.summary


def test_run_analysis_strips_think_tags_from_the_summary() -> None:
    model, calls, _prompts = _scripted_model(
        ["<think>internal plan</think>\nThe week cost 5.012 euros and stayed read-only."]
    )
    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=model)
    assert calls[0] == 1
    assert report.summary == _PROSE
    assert "<think>" not in report.summary


def test_run_analysis_retries_blank_output_once_then_falls_back() -> None:
    expected = _engine_report()
    model, calls, _prompts = _scripted_model(["  \n", "   "])
    report = run_analysis_sync(_spain_config(), DemoDataSource(), model=model)
    assert calls[0] == 2
    assert report == expected


@pytest.mark.parametrize("raw", [_JSON_SUMMARY, _FENCED_JSON, _TOOL_CALL_JSON])
def test_followup_retries_structured_output_then_keeps_prose(raw: str) -> None:
    deps = _demo_deps()
    model, calls, _prompts = _scripted_model([raw, "Import matches the cached period metrics."])
    reply = run_followup_sync(
        "How much energy was imported?",
        deps=deps,
        report=_engine_report(),
        model=model,
    )
    assert calls[0] == 2
    assert reply == "Import matches the cached period metrics."
    assert "{" not in reply


@pytest.mark.parametrize("raw", [_JSON_SUMMARY, _FENCED_JSON, _TOOL_CALL_JSON])
def test_followup_raises_a_clean_error_when_retry_is_exhausted(raw: str) -> None:
    model, calls, _prompts = _scripted_model([raw, raw])
    with pytest.raises(ValueError, match="unusable answer") as caught:
        run_followup_sync(
            "How much energy was imported?",
            deps=_demo_deps(),
            report=_engine_report(),
            model=model,
        )
    assert calls[0] == 2
    message = str(caught.value)
    assert "{" not in message
    assert "get_period_metrics" not in message
    assert "summary" not in message


def test_followup_strips_think_tags_from_the_answer() -> None:
    model, _calls, _prompts = _scripted_model(
        ["<think>call a tool</think>\nImport matches the cached period metrics."]
    )
    reply = run_followup_sync(
        "How much energy was imported?",
        deps=_demo_deps(),
        model=model,
    )
    assert reply == "Import matches the cached period metrics."
    assert "<think>" not in reply

    closing_only, _calls, _prompts = _scripted_model(
        ["Need the cached totals.</think>\nImport matches the cached period metrics."]
    )
    stripped = run_followup_sync(
        "How much energy was imported?",
        deps=_demo_deps(),
        model=closing_only,
    )
    assert stripped == "Import matches the cached period metrics."
    assert "</think>" not in stripped


def test_ollama_capabilities_disable_followup_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("ENERGY_ADVISOR_QA_MODE", raising=False)
    resolved = resolve_model("ollama:llama3.2")
    caps = model_capabilities("ollama:llama3.2", resolved=resolved)
    assert caps.provider == "ollama"
    assert caps.qa_uses_tools is False
    stamped = model_capabilities(resolved, resolved=resolved)
    assert stamped.provider == "ollama"
    assert stamped.qa_uses_tools is False


def test_qa_mode_override_selects_tools_or_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENERGY_ADVISOR_QA_MODE", "tools")
    resolved = resolve_model("ollama:llama3.2")
    assert model_capabilities("ollama:llama3.2", resolved=resolved).qa_uses_tools is True
    monkeypatch.setenv("ENERGY_ADVISOR_QA_MODE", "context")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    cloud = resolve_model("openai:gpt-4o-mini")
    assert model_capabilities("openai:gpt-4o-mini", resolved=cloud).qa_uses_tools is False


def test_cloud_capabilities_keep_followup_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")
    openai_caps = model_capabilities(
        "openai:gpt-4o-mini",
        resolved=resolve_model("openai:gpt-4o-mini"),
    )
    anthropic_caps = model_capabilities(
        "anthropic:claude-sonnet-4-5",
        resolved=resolve_model("anthropic:claude-sonnet-4-5"),
    )
    assert openai_caps.provider == "openai"
    assert openai_caps.qa_uses_tools is True
    assert anthropic_caps.provider == "anthropic"
    assert anthropic_caps.qa_uses_tools is True


def test_offline_function_model_keeps_followup_tools() -> None:
    model, _calls, _prompts = _scripted_model([_PROSE])
    caps = model_capabilities("ollama:llama3.2", resolved=model)
    assert caps.qa_uses_tools is True
    assert model_capabilities(model, resolved=model).qa_uses_tools is True


def test_ollama_followup_injects_context_instead_of_calling_tools() -> None:
    seen_tools: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.extend(tool.name for tool in info.function_tools)
        blob = " ".join(_prompt_texts(messages))
        assert "<snapshot>" in blob
        assert "total_import_kwh=" in blob
        assert "sensor.battery_soc" in blob
        assert "Call the tools" not in blob
        return ModelResponse(parts=[TextPart("Import matches the cached period metrics.")])

    with capture_run_messages() as messages:
        reply = run_followup_sync(
            "How much energy was imported?",
            deps=_demo_deps(),
            model=FunctionModel(script),
            capabilities=ModelCapabilities(provider="ollama", qa_uses_tools=False),
        )

    assert reply == "Import matches the cached period metrics."
    assert seen_tools == []
    assert not any(
        isinstance(part, ToolCallPart) for message in messages for part in message.parts
    )


def test_followup_provider_errors_are_sanitized() -> None:
    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise RuntimeError("provider failed at http://ollama.local:11434/v1 secret-token")

    with pytest.raises(ValueError, match="could not complete this question") as caught:
        run_followup_sync(
            "How much energy was imported?",
            deps=_demo_deps(),
            model=FunctionModel(boom),
        )
    message = str(caught.value)
    assert "ollama.local" not in message
    assert "secret-token" not in message
    assert "RuntimeError" not in message


def _offline_report_model() -> FunctionModel:
    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart("Demo week totals from the deterministic engine.")])

    return FunctionModel(script)


def test_api_analyze_never_returns_raw_json_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    model, calls, _prompts = _scripted_model([_JSON_SUMMARY, _JSON_SUMMARY])
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
            lambda *args, **kwargs: model,
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = TestClient(create_app(ServeSettings(demo=True, no_llm=False, model="ollama:llama3.2")))
    response = client.post("/api/analyze", json={"language": "en"})
    assert response.status_code == 200
    summary = response.json()["report"]["summary"]
    assert calls[0] == 2
    assert summary.startswith("This report covers")
    assert _JSON_SUMMARY not in response.text
    assert '{"summary"' not in summary


def test_api_ask_never_returns_raw_json_or_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    report_model = _offline_report_model()
    ask_model, calls, _prompts = _scripted_model([_TOOL_CALL_JSON, _FENCED_JSON])
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
            lambda *args, **kwargs: report_model,
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
            lambda *args, **kwargs: ask_model,
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = TestClient(create_app(ServeSettings(demo=True, no_llm=False, model="ollama:llama3.2")))
    analyze = client.post("/api/analyze", json={})
    assert analyze.status_code == 200
    ask = client.post("/api/ask", json={"question": "How much did we import?"})
    assert ask.status_code == 400
    payload = ask.json()
    assert calls[0] == 2
    assert "error" in payload
    assert "answer" not in payload
    assert _TOOL_CALL_JSON not in ask.text
    assert "```" not in ask.text
    assert "get_period_metrics" not in ask.text
    assert "Traceback" not in ask.text


def test_api_ask_retry_can_recover_plain_prose(monkeypatch: pytest.MonkeyPatch) -> None:
    report_model = _offline_report_model()
    ask_model, calls, _prompts = _scripted_model(
        [_JSON_SUMMARY, "Cached import is available without leaking JSON."]
    )
    monkeypatch.setattr(
        "energy_advisor.agent.advisor.resolve_model",
            lambda *args, **kwargs: report_model,
    )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.resolve_model",
            lambda *args, **kwargs: ask_model,
    )
    monkeypatch.setenv("ENERGY_ADVISOR_MODEL", "ollama:llama3.2")
    client = TestClient(create_app(ServeSettings(demo=True, no_llm=False, model="ollama:llama3.2")))
    assert client.post("/api/analyze", json={}).status_code == 200
    ask = client.post("/api/ask", json={"question": "How much did we import?"})
    assert ask.status_code == 200
    assert calls[0] == 2
    assert ask.json()["answer"] == "Cached import is available without leaking JSON."
    assert "{" not in ask.json()["answer"]


def test_cost_claimed_as_savings_allows_forward_looking_advice() -> None:
    report = _engine_report()
    assert (
        cost_claimed_as_savings(
            "To save money, shift heavy loads to sunny midday hours.",
            report,
        )
        is False
    )
    assert (
        cost_claimed_as_savings(
            "You could save money by checking your overnight baseload.",
            report,
        )
        is False
    )
    assert (
        cost_claimed_as_savings(
            "Potential savings apply if overnight baseload is shifted.",
            report,
        )
        is False
    )
    assert cost_claimed_as_savings("Para ahorrar, revise el consumo nocturno.", report) is False
    assert cost_claimed_as_savings("Podrías ahorrar desplazando cargas.", report) is False
    assert (
        cost_claimed_as_savings(
            "Potential savings of 1.20 euros if EV charging is shifted.",
            report,
        )
        is False
    )
    assert (
        cost_claimed_as_savings(
            "Shifting EV charging to cheap hours offers potential savings of 0.90 euros.",
            report,
        )
        is False
    )
    assert (
        cost_claimed_as_savings(
            "Ahorro potencial de 1,20 euros si se desplaza la carga del VE.",
            report,
        )
        is False
    )
    assert (
        cost_claimed_as_savings(
            "El importe es un ahorro potencial, no un ahorro ya realizado.",
            report,
        )
        is False
    )


def test_cost_claimed_as_savings_rejects_realized_polarity_inversions() -> None:
    report = _engine_report()
    assert cost_claimed_as_savings("The home saved a total of 18.36 euros.", report) is True
    assert cost_claimed_as_savings("Resulting in a savings of 2.37 euros.", report) is True
    assert cost_claimed_as_savings("Ahorraste 18,36 euros.", report) is True
    assert cost_claimed_as_savings("The net cost is savings.", report) is True
    assert cost_claimed_as_savings("The overnight spike is savings.", report) is True
    assert (
        cost_claimed_as_savings(
            "The overnight EV charging cost represents savings.",
            report,
        )
        is True
    )
    assert (
        cost_claimed_as_savings(
            "You could save money: the net cost of 5.01 euros is savings.",
            report,
        )
        is True
    )
    assert (
        cost_claimed_as_savings(
            "The overnight charging cost of 0.90 euros is savings.",
            report,
        )
        is True
    )


def test_followup_keeps_save_money_advice() -> None:
    advice = (
        "To save money, shift heavy loads to sunny midday hours. "
        "You could save money by checking your overnight baseload."
    )

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart(advice)])

    reply = run_followup_sync(
        "How would I save money and why?",
        deps=_demo_deps(),
        model=FunctionModel(script),
        report=_engine_report(),
    )
    assert reply == advice
    assert "The net cost paid is" not in reply


def test_deterministic_followup_includes_findings_and_actions() -> None:
    deps = _demo_deps()
    report = _engine_report()
    reply = deterministic_followup_answer(deps, report)
    assert "The net cost paid is 5.01 euros." in reply
    assert "Findings and actions:" in reply
    assert report.recommendations
    for item in report.recommendations:
        assert item.title in reply
        assert item.action in reply
    assert reply.strip() != "The net cost paid is 5.01 euros."
    overnight = [
        item for item in report.recommendations if item.finding_type == "high_overnight_baseload"
    ]
    assert overnight
    assert reply.count("The overnight spike") == 1


def test_spanish_deterministic_followup_is_not_flagged_as_savings() -> None:
    deps = AdvisorDeps(
        config=_spain_config(),
        data_source=DemoDataSource(),
        days=7,
        language="es",
    )
    report = build_engine_report(
        deps.period_metrics(),
        deps.findings(),
        deps.sensor_health(),
        language="es",
        grid_import=deps.config.entities.grid_import,
    )
    reply = deterministic_followup_answer(deps, report)
    assert "El coste neto pagado es 5.01 euros." in reply
    assert "Hallazgos y acciones:" in reply
    assert cost_claimed_as_savings(reply, report) is False


def test_followup_replaces_savings_claims_with_engine_figures() -> None:
    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart("This resulted in a savings of 2.3721 euros.")]
        )

    reply = run_followup_sync(
        "What happened on the overnight spike?",
        deps=_demo_deps(),
        model=FunctionModel(script),
        report=_engine_report(),
    )
    assert "savings of 2.37" not in reply
    assert "net cost paid" in reply
    assert "5.01" in reply
    assert "not savings" in reply


def test_ask_prompt_scopes_hourly_rows_to_the_asked_date() -> None:
    seen: list[str] = []

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        seen.extend(_prompt_texts(messages))
        return ModelResponse(parts=[TextPart("Overnight import is in the snapshot.")])

    run_followup_sync(
        "What was the hourly consumption on 2026-06-18?",
        deps=_demo_deps(),
        model=FunctionModel(script),
        capabilities=ModelCapabilities(provider="ollama", qa_uses_tools=False),
    )
    blob = "\n".join(seen)
    rows = _csv_rows(blob)
    assert "Date 2026-06-18 totals:" in blob
    assert "Date 2026-06-15 totals:" not in blob
    assert len(rows) == 24
    assert all(row.startswith("2026-06-18,") for row in rows)
    assert any(row.startswith("2026-06-18,01,0.80,") for row in rows)
    assert "Never say that hourly consumption data is missing" not in blob


def test_ask_prompt_reports_an_outside_window_date() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    prompt = followup_context_prompt(
        "What happened on 2026-06-01?",
        _demo_deps(),
        None,
    )
    assert "Date 2026-06-01: this date is outside the analysis window." in prompt
    assert _csv_rows(prompt) == []
    assert "2026-06-18,12," not in prompt


def test_context_prompt_includes_every_hour_and_daytime_solar() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    prompt = followup_context_prompt(
        "What would you need to provide more recommendations?",
        _demo_deps(),
        None,
    )
    rows = _csv_rows(prompt)
    assert "Daily totals:" in prompt
    assert "Date 2026-06-15 totals:" in prompt
    assert (
        "Hourly electricity CSV "
        '(date,hour,import_kwh,export_kwh,solar_kwh,ev_kwh,battery_soc_pct); '
        '"-" means a missing reading:'
    ) in prompt
    assert '"-" means a missing reading' in prompt
    assert "Configured but no hourly readings" in prompt
    assert len(rows) == 7 * 24
    hours_by_day: dict[str, set[str]] = {}
    for row in rows:
        day, hour, *_rest = row.split(",")
        hours_by_day.setdefault(day, set()).add(hour)
    assert set(hours_by_day) == {
        "2026-06-15",
        "2026-06-16",
        "2026-06-17",
        "2026-06-18",
        "2026-06-19",
        "2026-06-20",
        "2026-06-21",
    }
    assert all(hours == {f"{hour:02d}" for hour in range(24)} for hours in hours_by_day.values())
    midday = next(row for row in rows if row.startswith("2026-06-18,12,"))
    solar = Decimal(midday.split(",")[4])
    assert solar > 0
    overnight_solar = next(row for row in rows if row.startswith("2026-06-18,01,"))
    assert overnight_solar.split(",")[4] == "0.00"
    assert "overnight hours 01:00-04:00" not in prompt
    assert len(prompt) < 16000


def test_tool_prompt_includes_the_full_hourly_csv() -> None:
    from energy_advisor.agent.harness import followup_tool_prompt

    prompt = followup_tool_prompt(
        "How much solar was generated at midday?",
        _demo_deps(),
        None,
    )
    rows = _csv_rows(prompt)
    assert len(rows) == 7 * 24
    assert any(row.startswith("2026-06-18,12,") and Decimal(row.split(",")[4]) > 0 for row in rows)
    assert "Sensor coverage:" in prompt
    assert "Use the tools for every number." in prompt


def test_sensor_coverage_matches_configured_demo_sensors() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    prompt = followup_context_prompt(
        "What would you need to provide more recommendations?",
        _demo_deps(),
        None,
    )
    coverage = _coverage_block(prompt)
    available = coverage["available"]
    missing = coverage["not_tracked"]
    assert "hourly grid import" in available
    assert "hourly grid export" in available
    assert "hourly solar generation" in available
    assert "hourly EV charging" in available
    assert "hourly battery SoC" in available
    assert "tariff type tou" in available
    assert "EV charger" not in missing
    assert "battery SoC" not in missing
    assert "hourly solar generation" not in missing
    assert "per-appliance / HVAC / AC sub-meters" in missing
    assert "gas or heating meters" in missing
    assert "time-of-use tariff schedule" not in missing


def test_sensor_coverage_lists_unconfigured_ev_battery_and_flat_tariff() -> None:
    from energy_advisor.agent.harness import followup_context_prompt
    from energy_advisor.config import EntityMapping, TariffConfig
    from energy_advisor.demo_data import DemoDataSource

    deps = AdvisorDeps(
        config=AdvisorConfig(
            entities=EntityMapping(
                grid_import="sensor.grid_import_kwh",
                grid_export="sensor.grid_export_kwh",
                solar_production="sensor.solar_production_kwh",
            ),
            tariff=TariffConfig(
                kind="flat",
                import_rate_eur_per_kwh=0.18,
                export_compensation_eur_per_kwh=0.06,
            ),
        ),
        data_source=DemoDataSource(),
        days=7,
    )
    prompt = followup_context_prompt(
        "What would you need to provide more recommendations?",
        deps,
        None,
    )
    coverage = _coverage_block(prompt)
    available = coverage["available"]
    missing = coverage["not_tracked"]
    assert "hourly solar generation" in available
    assert "tariff type flat" in available
    assert "hourly EV charging" not in available
    assert "hourly battery SoC" not in available
    assert "EV charger" in missing
    assert "battery SoC" in missing
    assert "time-of-use tariff schedule" in missing
    assert "per-appliance / HVAC / AC sub-meters" in missing
    assert "gas or heating meters" in missing
    header = next(
        line for line in prompt.splitlines() if line.startswith("Hourly electricity CSV")
    )
    assert "ev_kwh" not in header
    assert "battery_soc_pct" not in header
    assert "solar_kwh" in header
    assert '"-" means a missing reading' in header


def test_multi_date_question_keeps_the_full_window_csv() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    prompt = followup_context_prompt(
        "Compare 2026-06-18 and 2026-06-20 solar, and also 2026-06-01.",
        _demo_deps(),
        None,
    )
    rows = _csv_rows(prompt)
    assert len(rows) == 7 * 24
    assert any(row.startswith("2026-06-18,12,") for row in rows)
    assert any(row.startswith("2026-06-20,12,") for row in rows)
    assert "Date 2026-06-15 totals:" in prompt
    assert "Date 2026-06-01: this date is outside the analysis window." in prompt


def test_repeated_single_date_still_focuses_on_that_day() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    prompt = followup_context_prompt(
        "On 2026-06-18, and again 2026-06-18, what was overnight import?",
        _demo_deps(),
        None,
    )
    rows = _csv_rows(prompt)
    assert len(rows) == 24
    assert all(row.startswith("2026-06-18,") for row in rows)
    assert "Date 2026-06-15 totals:" not in prompt


def test_long_window_caps_hourly_csv_to_the_most_recent_seven_days() -> None:
    from energy_advisor.agent.harness import followup_context_prompt

    deps = AdvisorDeps(config=_spain_config(), data_source=DemoDataSource(), days=14)
    prompt = followup_context_prompt(
        "What would you need to provide more recommendations?",
        deps,
        None,
    )
    rows = _csv_rows(prompt)
    days = {row.split(",", 1)[0] for row in rows}
    assert "Date 2026-06-08 totals:" in prompt
    assert "Date 2026-06-21 totals:" in prompt
    assert "Hourly CSV covers 2026-06-15 through 2026-06-21 (most recent 7 days)." in prompt
    assert len(rows) == 7 * 24
    assert days == {
        "2026-06-15",
        "2026-06-16",
        "2026-06-17",
        "2026-06-18",
        "2026-06-19",
        "2026-06-20",
        "2026-06-21",
    }
    assert "2026-06-08,12," not in prompt
    assert len(prompt) < 20000


def test_hourly_breakdown_includes_battery_soc_when_configured() -> None:
    hours = _demo_deps().hourly_breakdown("2026-06-18")[0].hours
    midday = next(hour for hour in hours if hour.hour == 12)
    assert midday.battery_soc_pct == Decimal("96")
    bare = AdvisorDeps(
        config=AdvisorConfig(
            entities=DEMO_ENTITIES.model_copy(update={"battery_soc": None, "ev_charger": None}),
            tariff=_spain_config().tariff,
        ),
        data_source=DemoDataSource(),
        days=7,
    )
    bare_midday = next(
        hour for hour in bare.hourly_breakdown("2026-06-18")[0].hours if hour.hour == 12
    )
    assert bare_midday.battery_soc_pct is None
    assert bare_midday.ev_charge_kwh is None


def _csv_rows(prompt: str) -> list[str]:
    rows: list[str] = []
    in_csv = False
    for line in prompt.splitlines():
        if line.startswith("Hourly electricity CSV"):
            in_csv = True
            continue
        if in_csv:
            if line.startswith("20") and "," in line:
                rows.append(line)
                continue
            break
    return rows


def _coverage_block(prompt: str) -> dict[str, str]:
    available = ""
    not_tracked = ""
    for line in prompt.splitlines():
        if line.startswith("Configured / available in this snapshot:"):
            available = line.split(":", 1)[1]
        elif line.startswith("Not tracked in this snapshot:"):
            not_tracked = line.split(":", 1)[1]
    assert available
    assert not_tracked
    return {"available": available, "not_tracked": not_tracked}


_ASK_TOOLS = {
    "get_tariff_and_setup",
    "get_period_metrics",
    "get_detected_findings",
    "get_sensor_health",
    "get_hourly_breakdown",
}


def _marked_states() -> list[dict]:
    """Demo home states plus devices whose ids and names exist nowhere else."""

    def item(entity_id: str, state: str, name: str, **attributes: object) -> dict:
        attributes = {"friendly_name": name, **attributes}
        return {"entity_id": entity_id, "state": state, "attributes": attributes}

    return [
        *demo_inventory_states(),
        item(
            "climate.zzmarker_lounge",
            "heat",
            "Quillfeather lounge",
            temperature=21,
            hvac_action="heating",
        ),
        item("binary_sensor.zzmarker_skylight", "on", "Quillfeather skylight",
             device_class="window"),
        item("switch.zzmarker_plug", "on", "Quillfeather plug", device_class="outlet"),
    ]


def _marked_inventory() -> HomeInventory:
    return classify_states(sanitize_states(_marked_states(), demo_entity_registry()))


def _recording_model(sent: list[str], tools: list[set[str]]) -> FunctionModel:
    """Record everything a request carries, calling every offered tool once."""

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools.append({tool.name for tool in info.function_tools})
        sent.append(ModelMessagesTypeAdapter.dump_json(messages).decode())
        sent.append(repr((info.function_tools, info.instructions)))
        returned = {
            part.tool_name
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        }
        pending = sorted(tools[-1] - returned)
        if pending:
            return ModelResponse(parts=[ToolCallPart(name, {}) for name in pending])
        return ModelResponse(parts=[TextPart("Read-only answer from the snapshot.")])

    return FunctionModel(script)


@pytest.mark.parametrize("language", ["en", "es"])
@pytest.mark.parametrize("qa_uses_tools", [True, False])
def test_inventory_and_proposals_never_reach_the_model(
    monkeypatch: pytest.MonkeyPatch, qa_uses_tools: bool, language: str
) -> None:
    sent: list[str] = []
    tools: list[set[str]] = []
    model = _recording_model(sent, tools)
    for target in ("advisor", "qa"):
        monkeypatch.setattr(
            f"energy_advisor.agent.{target}.resolve_model", lambda *args, **kwargs: model
        )
    monkeypatch.setattr(
        "energy_advisor.agent.qa.model_capabilities",
        lambda *args, **kwargs: ModelCapabilities(provider="ollama", qa_uses_tools=qa_uses_tools),
    )
    client = TestClient(
        create_app(
            ServeSettings(
                demo=True,
                no_llm=False,
                model="ollama:llama3.2",
                inventory_factory=_marked_inventory,
            )
        )
    )

    analyzed = client.post("/api/analyze", json={"language": language})
    assert analyzed.status_code == 200
    analysis_requests = len(tools)
    question = {"question": "What should I change?"}
    assert client.post("/api/ask", json=question).status_code == 200
    assert "event: done" in client.post("/api/ask/stream", json=question).text

    assert tools[:analysis_requests] == [set()] * analysis_requests
    expected_tools = _ASK_TOOLS if qa_uses_tools else set()
    assert len(tools) > analysis_requests >= 1
    assert all(names == expected_tools for names in tools[analysis_requests:])

    blob = "\n".join(sent)
    # The demo battery sensor is unavailable, so every Ask prompt names it.
    assert DEMO_ENTITIES.battery_soc in blob
    assert "What should I change?" in blob

    config = demo_advisor_config()
    configured = {value for value in config.entities.model_dump().values() if value}
    configured.update(config.tariff.price_entity_ids())
    inventory_only = [
        item for item in _marked_states() if item["entity_id"] not in configured
    ]
    proposals = analyzed.json()["proposals"]
    assert {item["kind"] for item in proposals} == {"manual", "automation"}
    assert any("Quillfeather" in item["title"] + str(item["yaml"]) for item in proposals)
    forbidden = {item["entity_id"] for item in inventory_only}
    forbidden.update(item["attributes"]["friendly_name"] for item in inventory_only)
    forbidden.update(item["title"] for item in proposals if item["source"] == "inventory")
    forbidden.update(("zzmarker", "Quillfeather", "exemplar", "climate.set_temperature"))
    for proposal in proposals:
        forbidden.update(
            line.strip().removeprefix("- ")
            for line in (proposal["yaml"] or "").splitlines()
            if "alias:" in line or "description:" in line
        )
    # A heating finding names its climate by entity id, and nothing else about it.
    heating = {
        item["evidence"]["entity_id"]
        for item in analyzed.json()["findings"]
        if item["code"] in THERMAL_FINDING_CODES
    }
    assert heating == {"climate.living_room"}
    forbidden -= heating
    forbidden.add("Living room heating")
    assert [text for text in sorted(forbidden) if text.lower() in blob.lower()] == []


def test_advisor_deps_carry_no_inventory_or_proposals() -> None:
    assert {item.name for item in fields(AdvisorDeps) if item.init} == {
        "config",
        "data_source",
        "days",
        "language",
        "end",
        "timezone",
        "thermal_findings",  # climate entity ids and numbers only, checked on construction
    }
