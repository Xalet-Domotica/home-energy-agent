"""Import-purity checks for ``energy_advisor.constraints.prose_guards``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
_PROBE = """
import sys

before = set(sys.modules)

import energy_advisor.constraints.prose_guards

banned = (
    "anthropic",
    "energy_advisor.agent",
    "httpx",
    "openai",
    "pydantic_ai",
    "socket",
    "websockets",
)
loaded = sorted(
    name
    for name in set(sys.modules) - before
    if any(name == root or name.startswith(root + ".") for root in banned)
)
print("\\n".join(loaded))
"""


def test_importing_prose_guards_loads_no_model_or_network_modules() -> None:
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
