"""Home Assistant add-on metadata and options.json translation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from energy_advisor.addon import (
    AddonOptionsError,
    apply_options_to_environ,
    load_options,
    public_options_summary,
    serve_argv,
)
from energy_advisor.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "home_energy_agent"
WORKFLOW = ROOT / ".github" / "workflows" / "addon-image.yml"
IMAGE = "ghcr.io/xalet-domotica/home-energy-agent"
ARCH_PLATFORMS = {"amd64": "linux/amd64", "aarch64": "linux/arm64"}


def test_repository_yaml_names_the_add_on_store() -> None:
    payload = yaml.safe_load((ROOT / "repository.yaml").read_text(encoding="utf-8"))
    assert payload["name"] == "Xalet Energy"
    assert payload["url"].startswith("https://github.com/")


def test_addon_config_yaml_matches_ingress_and_readonly_requirements() -> None:
    payload = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))
    assert payload["name"] == "Xalet Energy"
    assert payload["slug"] == "home_energy_agent"
    assert payload["arch"] == ["amd64", "aarch64"]
    assert payload["homeassistant_api"] is True
    assert payload["ingress"] is True
    assert payload["ingress_port"] == 8099
    assert payload["panel_icon"]
    assert payload["panel_title"] == "Xalet Energy"
    assert "config:ro" in payload["map"]
    assert payload["options"]["auto_discover"] is True
    assert payload["options"]["no_llm"] is True
    assert payload["schema"]["openai_api_key"] == "password?"
    assert payload["schema"]["anthropic_api_key"] == "password?"
    assert payload["schema"]["language"] == "list(en|es)"
    assert payload["schema"]["ev_charger_entity"] == "str?"
    assert payload["schema"]["battery_soc_entity"] == "str?"
    assert payload["version"] == "0.5.0"
    assert (ADDON / "Dockerfile").is_file()
    assert (ADDON / "run.sh").is_file()
    assert (ADDON / "DOCS.md").is_file()
    assert (ADDON / "CHANGELOG.md").is_file()
    dockerfile = (ADDON / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith("FROM python:3.11-slim@sha256:")
    assert "COPY src ./src" in dockerfile
    assert "COPY home_energy_agent/run.sh /run.sh" in dockerfile
    run_sh = (ADDON / "run.sh").read_text(encoding="utf-8")
    assert "energy_advisor.addon" in run_sh
    assert "SUPERVISOR_TOKEN" not in run_sh


def test_addon_uses_ghcr_image_and_keeps_a_single_source_tree() -> None:
    payload = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))
    assert payload["image"] == IMAGE
    assert not (ADDON / "src").exists()
    assert not (ADDON / "pyproject.toml").exists()
    assert (ROOT / "src" / "energy_advisor").is_dir()
    assert (ROOT / "pyproject.toml").is_file()


def test_ghcr_workflow_covers_every_declared_arch() -> None:
    config = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["permissions"]["contents"] == "read"
    publish = workflow["jobs"]["publish"]
    assert publish["permissions"]["packages"] == "write"
    assert "refs/heads/main" in publish["if"]
    mapped = {
        item["arch"]: item["platform"] for item in publish["strategy"]["matrix"]["include"]
    }
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    for arch in config["arch"]:
        assert arch in mapped
        assert mapped[arch] == ARCH_PLATFORMS[arch]
    assert workflow["env"]["IMAGE"] == IMAGE
    assert "{arch}" not in str(config["image"])
    assert "push-by-digest=true" in workflow_text
    manifest = workflow["jobs"]["manifest"]
    assert manifest["permissions"]["packages"] == "write"
    assert "refs/heads/main" in manifest["if"]
    assert "docker buildx imagetools create" in workflow_text
    pull_request = workflow["jobs"]["pull_request"]
    pr_mapped = {
        item["arch"]: item["platform"] for item in pull_request["strategy"]["matrix"]["include"]
    }
    assert pr_mapped == mapped
    build_step = next(
        step for step in pull_request["steps"] if step.get("uses") == "docker/build-push-action@v6"
    )
    assert build_step["with"]["push"] is False
    assert build_step["with"]["file"] == "home_energy_agent/Dockerfile"
    assert build_step["with"]["context"] == "."
    assert build_step["with"]["platforms"] == "${{ matrix.platform }}"
    assert workflow["jobs"]["version"]["outputs"]["version"]
    assert "yaml.safe_load" in workflow_text
    assert "latest" in workflow_text
    assert "GITHUB_TOKEN" in workflow_text


def test_default_options_start_auto_discover_without_llm() -> None:
    options = {
        "auto_discover": True,
        "demo": False,
        "no_llm": True,
        "language": "en",
    }
    argv = serve_argv(options)
    assert argv[:5] == ["serve", "--host", "0.0.0.0", "--port", "8099"]
    assert "--auto-discover" in argv
    assert "--no-llm" in argv
    assert "--demo" not in argv
    assert "--model" not in argv

    override_argv = serve_argv(
        {
            "auto_discover": True,
            "demo": False,
            "no_llm": True,
            "language": "en",
            "ev_charger_entity": "sensor.ev_charger_kwh",
            "battery_soc_entity": "sensor.battery_soc",
        }
    )
    assert "--auto-discover" in override_argv
    assert override_argv[override_argv.index("--ev-charger-entity") + 1] == "sensor.ev_charger_kwh"
    assert override_argv[override_argv.index("--battery-soc-entity") + 1] == "sensor.battery_soc"


def test_demo_mode_and_custom_config_path(tmp_path: Path) -> None:
    demo_argv = serve_argv({"demo": True, "auto_discover": True, "no_llm": True, "language": "es"})
    assert "--demo" in demo_argv
    assert "--auto-discover" not in demo_argv
    assert demo_argv[demo_argv.index("--language") + 1] == "es"

    config = tmp_path / "advisor.yaml"
    config.write_text("entities:\n  grid_import: sensor.grid\n", encoding="utf-8")
    live_argv = serve_argv(
        {
            "auto_discover": True,
            "demo": False,
            "config_path": str(config),
            "no_llm": False,
            "model": "ollama:llama3.2",
            "timeout": 12.5,
            "timezone": "Europe/Madrid",
            "language": "en",
        }
    )
    assert "--config" in live_argv
    assert str(config) in live_argv
    assert "--auto-discover" not in live_argv
    assert "--model" in live_argv
    assert "--timeout" in live_argv
    assert "--timezone" in live_argv


def test_options_json_sets_env_without_logging_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    options = {
        "auto_discover": True,
        "demo": False,
        "no_llm": False,
        "model": "openai:gpt-4o-mini",
        "openai_api_key": "sk-secret-openai",
        "anthropic_api_key": "sk-secret-anthropic",
        "ollama_base_url": "http://192.168.1.10:11434/v1",
        "timeout": 30,
        "language": "en",
        "timezone": "Europe/Madrid",
    }
    path = tmp_path / "options.json"
    path.write_text(json.dumps(options), encoding="utf-8")
    loaded = load_options(path)
    environ: dict[str, str] = {}
    applied = apply_options_to_environ(loaded, environ)
    assert applied["OPENAI_API_KEY"] == "sk-secret-openai"
    assert applied["ANTHROPIC_API_KEY"] == "sk-secret-anthropic"
    assert applied["ENERGY_ADVISOR_MODEL"] == "openai:gpt-4o-mini"
    assert applied["OLLAMA_BASE_URL"] == "http://192.168.1.10:11434/v1"
    assert applied["ENERGY_ADVISOR_TIMEOUT_SECONDS"] == "30"
    assert applied["ENERGY_ADVISOR_TIMEZONE"] == "Europe/Madrid"
    summary = public_options_summary(loaded)
    assert "sk-secret-openai" not in summary
    assert "sk-secret-anthropic" not in summary

    monkeypatch.setenv("ENERGY_ADVISOR_OPTIONS", str(path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")

    def boom(*_args: object, **_kwargs: object) -> int:
        raise RuntimeError("provider rejected sk-secret-openai")

    monkeypatch.setattr("energy_advisor.cli.main", boom)
    from energy_advisor.addon import main as addon_main

    code = addon_main()
    captured = capsys.readouterr()
    assert code != 0
    assert "sk-secret-openai" not in captured.out
    assert "sk-secret-openai" not in captured.err
    assert "[REDACTED]" in captured.err


def test_invalid_options_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(AddonOptionsError, match="language"):
        serve_argv({"language": "fr", "auto_discover": True})
    with pytest.raises(AddonOptionsError, match="demo"):
        serve_argv({"demo": True, "config_path": "/config/x.yaml"})
    missing = tmp_path / "missing.json"
    with pytest.raises(AddonOptionsError, match="not found"):
        load_options(missing)


def _write_options(tmp_path: Path, **extra: object) -> Path:
    path = tmp_path / "options.json"
    options = {"auto_discover": True, "demo": False, "no_llm": True, "language": "en"}
    path.write_text(json.dumps({**options, **extra}), encoding="utf-8")
    return path


def test_apply_flag_is_off_by_default_and_when_missing(tmp_path: Path) -> None:
    payload = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))
    assert payload["options"]["allow_automation_apply"] is False
    assert payload["schema"]["allow_automation_apply"] == "bool"

    # An options.json written before the option existed.
    missing = load_options(_write_options(tmp_path))
    assert "allow_automation_apply" not in missing
    assert "--allow-automation-apply" not in serve_argv(missing)

    off = load_options(_write_options(tmp_path, allow_automation_apply=False))
    assert "--allow-automation-apply" not in serve_argv(off)


def test_apply_flag_reaches_serve_argv(tmp_path: Path) -> None:
    options = load_options(_write_options(tmp_path, allow_automation_apply=True))
    argv = serve_argv(options)
    assert argv.count("--allow-automation-apply") == 1
    assert build_parser().parse_args(argv).allow_automation_apply is True


@pytest.mark.parametrize("value", ["maybe", 1, 0, [], {}])
def test_invalid_apply_flag_is_rejected(tmp_path: Path, value: object) -> None:
    path = _write_options(tmp_path, allow_automation_apply=value)
    with pytest.raises(AddonOptionsError, match="boolean"):
        load_options(path)
    with pytest.raises(AddonOptionsError, match="boolean"):
        serve_argv({"allow_automation_apply": value})


def test_live_addon_passes_events_db_and_demo_does_not(tmp_path: Path) -> None:
    config = tmp_path / "advisor.yaml"
    config.write_text("entities:\n  grid_import: sensor.grid\n", encoding="utf-8")
    for live in ({"auto_discover": True}, {"config_path": str(config)}):
        argv = serve_argv(live)
        assert argv[argv.index("--events-db") + 1] == "/data/events.db"
        assert build_parser().parse_args(argv).events_db == Path("/data/events.db")

    demo_argv = serve_argv({"demo": True, "allow_automation_apply": True})
    assert "--events-db" not in demo_argv
    assert build_parser().parse_args(demo_argv).events_db is None


@pytest.mark.parametrize("language", ["en", "es"])
def test_option_is_translated_in_both_languages(language: str) -> None:
    path = ADDON / "translations" / f"{language}.yaml"
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["configuration"]
    schema = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))["schema"]
    assert set(entries) == set(schema)
    option = entries["allow_automation_apply"]
    assert option["name"].strip()
    nothing_applied = {"en": "applies nothing", "es": "no aplica nada"}[language]
    assert nothing_applied in option["description"]


def test_root_dockerfile_still_defaults_to_standalone_cli() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith("FROM python:3.11-slim@sha256:")
    assert 'ENTRYPOINT ["energy-advisor"]' in dockerfile
    assert 'CMD ["analyze", "--demo", "--no-llm"]' in dockerfile
    assert main(["analyze", "--demo", "--no-llm", "--format", "json"]) == 0


def test_missing_option_means_no_extra_globs(tmp_path: Path) -> None:
    payload = yaml.safe_load((ADDON / "config.yaml").read_text(encoding="utf-8"))
    assert payload["options"]["protected_entities"] == []
    assert payload["schema"]["protected_entities"] == ["str"]

    # An options.json written before the option existed.
    for options in (
        load_options(_write_options(tmp_path)),
        load_options(_write_options(tmp_path, protected_entities=[])),
    ):
        argv = serve_argv(options)
        assert not any(item.startswith("--protected-entity") for item in argv)
        assert build_parser().parse_args(argv).protected_entity == []


def test_protected_entities_reach_serve_argv(tmp_path: Path) -> None:
    globs = ["switch.*pump*", "--demo", ""]
    options = load_options(_write_options(tmp_path, protected_entities=globs))

    argv = serve_argv(options)

    assert [item for item in argv if item.startswith("--protected-entity")] == [
        f"--protected-entity={glob}" for glob in globs
    ]
    args = build_parser().parse_args(argv)
    assert args.protected_entity == globs
    assert args.demo is False


@pytest.mark.parametrize("value", [None, "switch.pump", {}, 1, [1], [None]])
def test_non_list_protected_entities_is_rejected(tmp_path: Path, value: object) -> None:
    path = _write_options(tmp_path, protected_entities=value)
    with pytest.raises(AddonOptionsError, match="list of strings"):
        load_options(path)
    with pytest.raises(AddonOptionsError, match="list of strings"):
        serve_argv({"protected_entities": value})


def test_addon_trusts_only_the_supervisor() -> None:
    for options in ({}, {"demo": True}, {"allow_automation_apply": True}):
        argv = serve_argv(options)
        assert [item for item in argv if item.startswith("--write-client")] == [
            "--write-client=172.30.32.2"
        ]
        assert build_parser().parse_args(argv).write_client == ["172.30.32.2"]
