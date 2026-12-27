"""Public result and error types for Home Assistant discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from energy_advisor.config import AdvisorConfig
from energy_advisor.ha_client import HomeAssistantError


class DiscoveryError(HomeAssistantError):
    """Energy Dashboard discovery failed, or the prefs cannot form a config."""


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Mapped advisor config plus diagnostics that YAML cannot hold."""

    config: AdvisorConfig | None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    yaml_text: str = ""
    raw_prefs: Mapping[str, Any] = field(default_factory=dict)
