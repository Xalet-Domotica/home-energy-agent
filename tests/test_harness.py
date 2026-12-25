"""Output guardrails, retry/fallback, and model-capability selection."""

from __future__ import annotations

from decimal import Decimal

import pydantic_ai.models as pydantic_models
import pytest
from fastapi.testclient import TestClient
from pydantic_ai import ModelResponse, TextPart, capture_run_messages
from pydantic_ai.messages import ModelMessage, ToolCallPart, UserPromptPart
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
from energy_advisor.demo_data import DEMO_ENTITIES, DemoDataSource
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
    assert "Date 2026-06-18:" in blob
    assert "Date 2026-06-15:" not in blob
    assert "01:00 import=0.80" in blob
    assert "Never say that hourly consumption data is missing" not in blob
