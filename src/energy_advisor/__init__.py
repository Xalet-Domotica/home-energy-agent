"""Home energy advisor.

Milestones 1 and 2 are the deterministic core: validated config, kWh and euro
math, a read-only Home Assistant client, and anomaly detectors. Milestone 3
adds a Pydantic AI layer that explains those numbers and cannot invent them.
Milestone 5 adds the ``energy-advisor`` CLI and a Docker image.
``energy-advisor serve`` starts the local web UI.
The action gateway, ``energy_advisor.gateway``, is the only code that writes to
Home Assistant.
"""

__version__ = "0.1.0"
