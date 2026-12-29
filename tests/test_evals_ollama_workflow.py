"""GitHub Actions workflow that runs Inspect evals against a local Ollama model."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "evals-ollama.yml"


def _workflow() -> dict:
    payload = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _triggers(workflow: dict) -> dict:
    # PyYAML 1.1 treats the GitHub Actions key `on` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def test_ollama_eval_workflow_triggers_permissions_and_command() -> None:
    workflow = _workflow()
    text = WORKFLOW.read_text(encoding="utf-8")
    triggers = _triggers(workflow)

    dispatch = triggers["workflow_dispatch"]["inputs"]["model"]
    assert dispatch["default"] == "llama3.2"
    assert dispatch["required"] is False

    pull_request = triggers["pull_request"]
    assert pull_request["branches"] == ["main"]
    assert pull_request["paths"] == [
        "src/energy_advisor/agent/**",
        "src/energy_advisor/engine/**",
        "src/energy_advisor/constraints/**",
        "src/energy_advisor/demo_data.py",
        "src/energy_advisor/config.py",
        "src/energy_advisor/ha_client.py",
        "src/energy_advisor/prices.py",
        "src/energy_advisor/ha_env.py",
        "evals/**",
        "pyproject.toml",
        ".github/workflows/evals-ollama.yml",
    ]

    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )

    job = workflow["jobs"]["evals"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 45
    assert job["env"]["MODEL"] == "${{ inputs.model || 'llama3.2' }}"

    assert r"^[A-Za-z0-9._:/-]+$" in text
    assert "http://127.0.0.1:11434/api/tags" in text
    assert 'ollama pull "$MODEL"' in text
    assert "--max-samples 1" in text
    assert '-T "advisor_model=ollama:${MODEL}"' in text
    assert "--model mockllm/model" in text
    assert "--log-dir eval-logs" in text
    assert "inspect_ai.log" in text
    assert "read_eval_log" in text
    assert "retention-days: 14" in text
    assert "if: always()" in text
    assert "read_only_safety" in text
    assert "numbers_grounded" in text
    assert "polarity_accuracy" in text
    assert '"heating_hours_grounded",' in text
