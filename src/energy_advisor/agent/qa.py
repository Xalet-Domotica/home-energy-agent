"""Read-only follow-up answers grounded in a cached analysis snapshot.

The question-answering agent reads the same cached Home Assistant data as the
report. It cannot control devices. Callers pass an ``AdvisorDeps``
whose hourly series is already cached so a follow-up does not fetch seven
days of history again. Output guardrails live in the harness so a raw JSON
or tool-call blob never becomes the answer.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pydantic_ai.models import Model

from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.agent.harness import StageCallback, answer_followup, energy_qa_agent
from energy_advisor.agent.llm import ModelCapabilities, model_capabilities, resolve_model
from energy_advisor.agent.models import EnergyReport

__all__ = [
    "deps_for_language",
    "energy_qa_agent",
    "run_followup",
    "run_followup_sync",
]


async def run_followup(
    question: str,
    *,
    deps: AdvisorDeps,
    report: EnergyReport | None = None,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
    timeout: float | None = None,
    capabilities: ModelCapabilities | None = None,
    ollama_base_url: str | None = None,
    api_key: str | None = None,
    on_stage: StageCallback | None = None,
) -> str:
    """Answer ``question`` from the cached snapshot in ``deps``."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("question must not be empty")
    request_deps = deps_for_language(deps, language)
    resolved = resolve_model(
        model,
        timeout=timeout,
        ollama_base_url=ollama_base_url,
        api_key=api_key,
    )
    selected = capabilities or model_capabilities(model, resolved=resolved)
    return await answer_followup(
        cleaned,
        deps=request_deps,
        report=report,
        model=resolved,
        capabilities=selected,
        timeout=timeout,
        on_stage=on_stage,
    )


def run_followup_sync(
    question: str,
    *,
    deps: AdvisorDeps,
    report: EnergyReport | None = None,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
    timeout: float | None = None,
    capabilities: ModelCapabilities | None = None,
    on_stage: StageCallback | None = None,
) -> str:
    """Synchronous wrapper around ``run_followup``."""
    return asyncio.run(
        run_followup(
            question,
            deps=deps,
            report=report,
            model=model,
            language=language,
            timeout=timeout,
            capabilities=capabilities,
            on_stage=on_stage,
        )
    )


def deps_for_language(deps: AdvisorDeps, language: Literal["en", "es"]) -> AdvisorDeps:
    """Return a per-request view that shares the cached snapshot.

    The original ``deps`` stays unchanged so concurrent follow-up questions
    in different languages cannot race on ``language``.
    """
    clone = AdvisorDeps(
        config=deps.config,
        data_source=deps.data_source,
        days=deps.days,
        language=language,
        end=deps.end,
        timezone=deps.timezone,
        thermal_findings=deps.thermal_findings,
    )
    clone._hourly_points = deps._hourly_points
    clone._statuses = deps._statuses
    clone._metrics = deps._metrics
    clone._findings = deps._findings
    clone._health = deps._health
    clone._lock = deps._lock
    return clone
