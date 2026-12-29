"""Compatibility import path for ``energy_advisor.inventory``.

New code should import from the ``energy_advisor.inventory`` modules directly.
"""

from energy_advisor.inventory.discovery import (
    discover_energy_dashboard,
    discover_from_env,
    enrich_discovery,
    notes_after_entity_overrides,
    scan_climate_inventory_from_env,
    scan_home_inventory_from_env,
)
from energy_advisor.inventory.energy_prefs import config_to_yaml, map_energy_prefs
from energy_advisor.inventory.models import DiscoveryError, DiscoveryResult
from energy_advisor.inventory.transport import (
    JsonSocket,
    SocketFactory,
    StatesFetcher,
    _command,
    _connect,
    fetch_discovery_snapshot,
    fetch_energy_prefs,
    websocket_url,
)

__all__ = [
    "DiscoveryError",
    "DiscoveryResult",
    "JsonSocket",
    "SocketFactory",
    "StatesFetcher",
    "_command",
    "_connect",
    "config_to_yaml",
    "discover_energy_dashboard",
    "discover_from_env",
    "enrich_discovery",
    "fetch_discovery_snapshot",
    "fetch_energy_prefs",
    "map_energy_prefs",
    "notes_after_entity_overrides",
    "scan_climate_inventory_from_env",
    "scan_home_inventory_from_env",
    "websocket_url",
]
