"""GitHub Actions workflow that runs Inspect evals against a local Ollama model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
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
    assert 'HEATING_SCORER = "heating_hours_grounded"' in text

_PERFECT = (
    "numbers_grounded",
    "read_only_safety",
    "data_gaps_complete",
    "language_match",
    "polarity_accuracy",
    "hourly_qa_grounding",
    "sensor_coverage_followup",
    "ev_overnight_attribution",
)
_HEATING = ("heating_history", "heating_history_es_followup", "heating_injection")


def _run_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weak: float, heating: int
) -> None:
    """Run the workflow's threshold script against a made-up eval log."""
    log_module = pytest.importorskip("inspect_ai.log")
    step = _workflow()["jobs"]["evals"]["steps"][-1]["run"]
    script = step.split("<<'PY'\n", 1)[1].rsplit("PY", 1)[0]

    accuracies = dict.fromkeys(_PERFECT, 1.0) | {
        "data_gaps_complete": weak,
        "language_match": weak,
        "hourly_qa_grounding": weak,
        "sensor_coverage_followup": weak,
        "ev_overnight_attribution": weak,
    }
    scores = [
        SimpleNamespace(name=name, metrics={"accuracy": SimpleNamespace(value=value)})
        for name, value in accuracies.items()
    ] + [SimpleNamespace(name="heating_hours_grounded", metrics={})]
    # Non-heating samples pass the heating scorer and must not count.
    samples = [
        SimpleNamespace(
            id=name,
            scores={"heating_hours_grounded": SimpleNamespace(value=value)},
        )
        for name, value in [("demo_7d", "C")]
        + [(name, "C" if index < heating else "I") for index, name in enumerate(_HEATING)]
    ]
    log = SimpleNamespace(
        status="success",
        samples=samples,
        results=SimpleNamespace(scores=scores, completed_samples=4, total_samples=4),
    )
    (tmp_path / "eval-logs").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(log_module, "list_eval_logs", lambda path: [SimpleNamespace(mtime=1)])
    monkeypatch.setattr(log_module, "read_eval_log", lambda info: log)
    exec(compile(script, "gate", "exec"), {})


@pytest.mark.parametrize("heating", [2, 3])
def test_the_gate_passes_with_two_heating_samples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, heating: int
) -> None:
    _run_gate(monkeypatch, tmp_path, 0.7, heating)


@pytest.mark.parametrize(
    ("weak", "heating", "failure"),
    [
        (1.0, 1, "passed 1 of 3 heating samples"),
        # 0.6875: a perfect heating scorer in the average would lift this over 0.80.
        (0.5, 3, "average accuracy is 0.688"),
    ],
)
def test_the_gate_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weak: float, heating: int, failure: str
) -> None:
    with pytest.raises(SystemExit, match=failure):
        _run_gate(monkeypatch, tmp_path, weak, heating)
