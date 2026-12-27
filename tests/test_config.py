"""Config loading and tariff validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from energy_advisor.config import (
    AdvisorConfig,
    EntityMapping,
    TariffConfig,
    TariffPeriod,
    apply_entity_overrides,
    load_config,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


def test_example_config_loads() -> None:
    config = load_config(EXAMPLE)

    assert config.entities.grid_import == "sensor.grid_import_kwh"
    assert config.entities.grid_export == "sensor.grid_export_kwh"
    assert config.entities.solar_production == "sensor.solar_production_kwh"
    assert config.entities.battery_soc == "sensor.battery_soc"
    assert config.entities.ev_charger == "sensor.ev_charger_kwh"
    assert config.tariff.kind == "flat"
    assert config.tariff.import_rate_eur_per_kwh == 0.18
    assert config.tariff.export_compensation_eur_per_kwh == 0.06
    assert config.tariff.cap_export_credit_at_import_cost is True
    assert config.tariff.periods is None


def test_load_config_reads_a_tou_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
entities:
  grid_import: sensor.grid_import_kwh
tariff:
  kind: tou
  export_compensation_eur_per_kwh: 0.04
  cap_export_credit_at_import_cost: false
  periods:
    - start_hour: 0
      end_hour: 23
      import_rate_eur_per_kwh: 0.11
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.entities.grid_export is None
    assert config.tariff.kind == "tou"
    assert config.tariff.import_rate_for_hour(0) == 0.11
    assert config.tariff.import_rate_for_hour(23) == 0.11
    assert config.tariff.cap_export_credit_at_import_cost is False


def test_load_config_rejects_a_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(path)


def test_flat_tariff_requires_an_import_rate() -> None:
    with pytest.raises(ValidationError, match="flat tariff requires import_rate_eur_per_kwh"):
        TariffConfig(kind="flat")


def test_flat_tariff_rejects_a_negative_rate() -> None:
    with pytest.raises(ValidationError):
        TariffConfig(kind="flat", import_rate_eur_per_kwh=-0.01)


def test_export_compensation_must_be_non_negative() -> None:
    with pytest.raises(ValidationError):
        TariffConfig(
            kind="flat",
            import_rate_eur_per_kwh=0.2,
            export_compensation_eur_per_kwh=-0.01,
        )


def test_flat_tariff_rejects_periods() -> None:
    with pytest.raises(ValidationError, match="flat tariff does not use periods"):
        TariffConfig(
            kind="flat",
            import_rate_eur_per_kwh=0.1,
            periods=[TariffPeriod(start_hour=0, end_hour=23, import_rate_eur_per_kwh=0.1)],
        )


def test_tou_tariff_rejects_a_top_level_import_rate() -> None:
    with pytest.raises(ValidationError, match="not import_rate_eur_per_kwh"):
        TariffConfig(
            kind="tou",
            import_rate_eur_per_kwh=0.1,
            periods=[TariffPeriod(start_hour=0, end_hour=23, import_rate_eur_per_kwh=0.2)],
        )


def test_tou_tariff_requires_periods() -> None:
    with pytest.raises(ValidationError, match="tou tariff requires periods"):
        TariffConfig(kind="tou")


def test_tou_tariff_rejects_missing_hours() -> None:
    with pytest.raises(ValidationError, match="missing hours"):
        TariffConfig(
            kind="tou",
            periods=[TariffPeriod(start_hour=0, end_hour=22, import_rate_eur_per_kwh=0.1)],
        )


def test_tou_tariff_rejects_overlapping_hours() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        TariffConfig(
            kind="tou",
            periods=[
                TariffPeriod(start_hour=0, end_hour=12, import_rate_eur_per_kwh=0.1),
                TariffPeriod(start_hour=12, end_hour=23, import_rate_eur_per_kwh=0.2),
            ],
        )


@pytest.mark.parametrize("hour", [-1, 24])
def test_period_hours_must_be_between_0_and_23(hour: int) -> None:
    with pytest.raises(ValidationError):
        TariffPeriod(start_hour=hour, end_hour=0, import_rate_eur_per_kwh=0.1)
    with pytest.raises(ValidationError):
        TariffPeriod(start_hour=0, end_hour=hour, import_rate_eur_per_kwh=0.1)


def test_period_start_must_not_follow_end() -> None:
    with pytest.raises(ValidationError, match="start_hour must be less than or equal to end_hour"):
        TariffPeriod(start_hour=18, end_hour=7, import_rate_eur_per_kwh=0.1)


def test_period_rejects_a_negative_rate() -> None:
    with pytest.raises(ValidationError):
        TariffPeriod(start_hour=0, end_hour=23, import_rate_eur_per_kwh=-0.05)


def test_sensor_tariff_loads_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
entities:
  grid_import: sensor.grid_import_kwh
  grid_export: sensor.grid_export_kwh
tariff:
  kind: sensor
  import_price_entity: sensor.electricity_price
  export_price_entity: sensor.export_price
  export_compensation_eur_per_kwh: 0.04
  cap_export_credit_at_import_cost: true
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.tariff.kind == "sensor"
    assert config.tariff.import_price_entity == "sensor.electricity_price"
    assert config.tariff.export_price_entity == "sensor.export_price"
    assert config.tariff.export_compensation_eur_per_kwh == 0.04
    assert config.tariff.price_entity_ids() == (
        "sensor.electricity_price",
        "sensor.export_price",
    )


def test_sensor_tariff_allows_omitted_export_price_entity() -> None:
    tariff = TariffConfig(kind="sensor", import_price_entity="sensor.electricity_price")

    assert tariff.export_price_entity is None
    assert tariff.export_compensation_eur_per_kwh == 0
    with pytest.raises(ValueError, match="price sensor"):
        tariff.import_rate_for_hour(10)


def test_sensor_tariff_requires_import_price_entity() -> None:
    with pytest.raises(ValidationError, match="import_price_entity"):
        TariffConfig(kind="sensor")


def test_sensor_tariff_rejects_flat_and_tou_fields() -> None:
    with pytest.raises(ValidationError, match="does not use import_rate_eur_per_kwh"):
        TariffConfig(
            kind="sensor",
            import_price_entity="sensor.electricity_price",
            import_rate_eur_per_kwh=0.18,
        )
    with pytest.raises(ValidationError, match="does not use periods"):
        TariffConfig(
            kind="sensor",
            import_price_entity="sensor.electricity_price",
            periods=[TariffPeriod(start_hour=0, end_hour=23, import_rate_eur_per_kwh=0.1)],
        )


def test_flat_and_tou_reject_price_entities() -> None:
    with pytest.raises(ValidationError, match="flat tariff does not use price entities"):
        TariffConfig(
            kind="flat",
            import_rate_eur_per_kwh=0.18,
            import_price_entity="sensor.electricity_price",
        )
    with pytest.raises(ValidationError, match="tou tariff does not use price entities"):
        TariffConfig(
            kind="tou",
            periods=[TariffPeriod(start_hour=0, end_hour=23, import_rate_eur_per_kwh=0.1)],
            export_price_entity="sensor.export_price",
        )


def test_grid_import_entity_is_required() -> None:
    with pytest.raises(ValidationError):
        AdvisorConfig.model_validate(
            {
                "entities": {},
                "tariff": {"kind": "flat", "import_rate_eur_per_kwh": 0.1},
            }
        )


def test_entity_overrides_layer_on_discovered_meters() -> None:
    config = AdvisorConfig(
        entities=EntityMapping(grid_import="sensor.grid_import_kwh"),
        tariff=TariffConfig(kind="flat", import_rate_eur_per_kwh=0.18),
    )
    updated = apply_entity_overrides(
        config,
        ev_charger_entity="sensor.ev_charger_kwh",
        battery_soc_entity="sensor.battery_soc",
    )
    assert updated.entities.grid_import == "sensor.grid_import_kwh"
    assert updated.entities.ev_charger == "sensor.ev_charger_kwh"
    assert updated.entities.battery_soc == "sensor.battery_soc"
    with pytest.raises(ValueError, match="entity id"):
        apply_entity_overrides(config, ev_charger_entity="not an entity")


_PRIVATE_IDS = [
    "person.alex",
    "device_tracker.phone",
    "zone.home",
    "camera.front_door",
    "calendar.family",
    "input_text.note",
    " Device_Tracker.Phone ",
]
_FLAT = {"kind": "flat", "import_rate_eur_per_kwh": 0.1}


@pytest.mark.parametrize("entity_id", _PRIVATE_IDS)
@pytest.mark.parametrize(
    "role", ["grid_import", "grid_export", "solar_production", "battery_soc", "ev_charger"]
)
def test_private_domain_is_rejected_for_every_entity_role(role: str, entity_id: str) -> None:
    entities = {"grid_import": "sensor.grid", role: entity_id}
    with pytest.raises(ValidationError) as caught:
        AdvisorConfig.model_validate({"entities": entities, "tariff": _FLAT})

    message = str(caught.value)
    assert f"entities.{role}" in message
    assert "private domains" in message
    assert entity_id.strip() not in message
    with pytest.raises(ValidationError, match="private domains"):
        EntityMapping.model_validate(entities)


@pytest.mark.parametrize("role", ["import_price_entity", "export_price_entity"])
def test_private_domain_is_rejected_for_price_entities(role: str) -> None:
    fields = {"import_price_entity": "sensor.price", role: "person.alex"}
    with pytest.raises(ValidationError) as caught:
        TariffConfig(kind="sensor", **fields)

    message = str(caught.value)
    assert role in message
    assert "private domains" in message
    assert "person.alex" not in message


@pytest.mark.parametrize(
    "entity_id",
    ["sensor.grid_import_kwh", "input_number.price", "number.price", "tibber:energy_consumption"],
)
def test_ordinary_and_external_statistic_ids_still_load(tmp_path: Path, entity_id: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"""
entities:
  grid_import: {entity_id}
tariff:
  kind: sensor
  import_price_entity: {entity_id}
""",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.entities.grid_import == entity_id
    assert config.tariff.import_price_entity == entity_id


@pytest.mark.parametrize("role", ["ev_charger", "battery_soc"])
@pytest.mark.parametrize("entity_id", _PRIVATE_IDS)
def test_entity_overrides_reject_private_domains(role: str, entity_id: str) -> None:
    config = AdvisorConfig(
        entities=EntityMapping(grid_import="sensor.grid_import_kwh"),
        tariff=TariffConfig(kind="flat", import_rate_eur_per_kwh=0.18),
    )

    with pytest.raises(ValueError, match=f"{role}: .*private domains") as caught:
        apply_entity_overrides(config, **{f"{role}_entity": entity_id})
    assert entity_id.strip() not in str(caught.value)
