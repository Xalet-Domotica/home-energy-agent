"""A setback built from history never raises what the past week shows, and stays put.

Climate history goes through ``detect_thermal_findings``, ``setpoint_limits`` and
``build_proposals`` together, as in ``/api/analyze``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import pytest

from energy_advisor.demo_data import DEMO_END, DEMO_TARIFF, demo_home_inventory
from energy_advisor.engine.proposals import Proposal, build_proposals, payload_hash
from energy_advisor.engine.thermal import climate_window, detect_thermal_findings, setpoint_limits
from energy_advisor.ha_client import ClimateHistory, ClimateTransition
from energy_advisor.inventory.models import HomeInventory, InventoryEntity

_ENTITY = "climate.living_room"
_NIGHT = f"inventory:climate_night_setback:{_ENTITY}"
_DAY = f"inventory:climate_day_setback:{_ENTITY}"
_START, _ = climate_window(DEMO_END)

Changes = Sequence[tuple[float, float]]  # (hour of day, setpoint)


def _history(
    changes: Changes, initial: float | None = None, heating: bool = True
) -> ClimateHistory:
    """The same ``changes`` every day, from the day before the window on.

    ``heating`` adds runtime from 00:00 to 03:00, for the overnight finding. A home
    without a schedule of its own has no changes, only its ``initial`` setpoint.
    """
    events: list[tuple[datetime, float | None, str | None]] = []
    for day in range(-1, 7):
        midnight = _START + timedelta(days=day)
        events += [(midnight + timedelta(hours=hour), value, None) for hour, value in changes]
        events += [(midnight, None, "heating" if heating else "idle")]
        events += [(midnight + timedelta(hours=3), None, "idle")]
    events.sort(key=lambda item: item[0])
    setpoint = changes[-1][1] if initial is None else initial
    action = "idle"
    rows: list[ClimateTransition] = [
        ClimateTransition(_START - timedelta(days=1), "heat", action, setpoint)
    ]
    for at, value, changed in events:
        setpoint = setpoint if value is None else value
        action = action if changed is None else changed
        rows.append(ClimateTransition(at, "heat", action, setpoint))
    # One row per instant, the last one, clipped to the window as Home Assistant does.
    latest = {row.at: row for row in rows}
    opening = [row for at, row in sorted(latest.items()) if at <= _START][-1]
    later = [row for at, row in sorted(latest.items()) if at > _START]
    return ClimateHistory(
        (ClimateTransition(_START, opening.state, opening.hvac_action, opening.setpoint), *later)
    )


def _cards(
    history: ClimateHistory, inventory: HomeInventory | None = None
) -> dict[str, Proposal]:
    histories = {_ENTITY: history}
    proposals = build_proposals(
        inventory or demo_home_inventory(),
        detect_thermal_findings(histories, DEMO_END),
        DEMO_TARIFF,
        language="en",
        setpoint_limits=setpoint_limits(histories, DEMO_END),
    )
    return {item.id: item for item in proposals if _ENTITY in item.id}


def _automations(cards: dict[str, Proposal]) -> dict[str, list[tuple[str, float | None]]]:
    return {
        key: [(spec.triggers[0].at, spec.actions[0].temperature) for spec in card.automations]
        for key, card in cards.items()
        if card.automations
    }


# 22 °C 07-09, else 18: 09:00 -> 21 and 17:00 -> 22 would both raise.
_MORNING_BOOST = ((7, 22.0), (9, 18.0))
# 22 °C 19-23, else 17.
_EVENING_BOOST = ((19, 22.0), (23, 17.0))
# 17 °C 07-10, 21 °C 10-23, 18 at night: 07:00 -> 21 would raise.
_LATE_START = ((7, 17.0), (10, 21.0), (23, 18.0))


def test_a_morning_boost_gets_no_day_automation() -> None:
    cards = _cards(_history(_MORNING_BOOST))

    assert _automations(cards) == {_NIGHT: [("23:00:00", 17.0), ("07:00:00", 18.0)]}
    assert cards[f"finding:high_daytime_setpoint:{_ENTITY}"].kind == "manual"


def test_an_evening_boost_is_never_raised() -> None:
    cards = _cards(_history(_EVENING_BOOST))

    # The night restore would be the evening 22 °C, over a 17 °C morning.
    assert _automations(cards) == {}
    assert cards[f"finding:overnight_heating:{_ENTITY}"].kind == "manual"
    assert cards[f"finding:high_daytime_setpoint:{_ENTITY}"].kind == "manual"


def test_a_late_morning_start_gets_no_restore_at_seven() -> None:
    cards = _cards(_history(_LATE_START))

    assert _NIGHT not in cards
    assert cards[f"finding:overnight_heating:{_ENTITY}"].kind == "manual"
    assert _automations(cards) == {}


@pytest.mark.parametrize(
    ("changes", "code"),
    [(_LATE_START, "overnight_heating"), (_MORNING_BOOST, "high_daytime_setpoint")],
)
def test_the_manual_card_says_an_applied_setback_keeps_running(
    changes: Changes, code: str
) -> None:
    manual = _cards(_history(changes))[f"finding:{code}:{_ENTITY}"]

    assert "it keeps running" in manual.steps[-1]
    assert "history list" in manual.steps[-1]


def test_a_brief_dip_is_enough_to_veto() -> None:
    steady = ((0, 22.0),)
    dipped = ((0, 22.0), (12, 20.0), (12.25, 22.0))

    assert _DAY in _cards(_history(steady))
    assert _DAY not in _cards(_history(dipped))


def test_a_schedule_change_a_few_seconds_late_does_not_veto() -> None:
    late = 7 + 20 / 3600
    cards = _cards(_history(((late, 21.0), (23, 19.0))))

    assert _automations(cards)[_NIGHT] == [("23:00:00", 19.0), ("07:00:00", 21.0)]


def test_an_unknown_span_is_not_safe() -> None:
    history = _history(((0, 22.0),))
    gone = _START + timedelta(days=3, hours=9)
    rows = sorted(
        (
            *history.transitions,
            ClimateTransition(gone, "unavailable", None, None),
            ClimateTransition(gone + timedelta(hours=3), "heat", "idle", 22.0),
        ),
        key=lambda item: item.at,
    )
    broken = ClimateHistory(tuple(rows))

    assert "min_setpoint_09_17_c" not in setpoint_limits({_ENTITY: broken}, DEMO_END)[_ENTITY]
    assert _DAY not in _cards(broken)


def test_no_history_has_no_limits() -> None:
    assert setpoint_limits({_ENTITY: ClimateHistory()}, DEMO_END) == {}


def _scanned(temperature: float) -> HomeInventory:
    return HomeInventory(
        (InventoryEntity(_ENTITY, "climate", "heat", "climate", temperature=temperature),)
    )


@pytest.mark.parametrize(
    ("changes", "current", "offered"),
    [
        (((0, 20.0),), 20.0, True),
        (_MORNING_BOOST, 22.0, True),  # evening 18 °C, so 17 / 18 whatever the scan says
        (_EVENING_BOOST, 22.0, False),
        (_LATE_START, 21.0, False),  # 07:00 -> 21 would raise a 17 °C morning
    ],
)
def test_the_snapshot_setback_has_the_same_veto(
    changes: Changes, current: float, offered: bool
) -> None:
    # Idle nights: no overnight finding, so the card would come from the scan.
    cards = _cards(_history(changes, heating=False), _scanned(current))

    assert (_NIGHT in cards) is offered


def test_the_snapshot_setback_without_history_is_unchanged() -> None:
    assert _NIGHT in _cards(ClimateHistory(), _scanned(22.0))


def test_a_night_setpoint_is_rounded_down() -> None:
    cards = _cards(_history(((7, 21.75), (23, 17.25))))

    assert _automations(cards)[_NIGHT] == [("23:00:00", 17.0), ("07:00:00", 21.5)]


def _applied(base: float, *cards: Proposal) -> ClimateHistory:
    """A home with no schedule of its own at ``base``, running the automations of ``cards``."""
    changes = sorted(
        (int(spec.triggers[0].at[:2]), spec.actions[0].temperature)
        for card in cards
        for spec in card.automations
    )
    return _history(changes, initial=base)


@pytest.mark.parametrize("base", [21.5, 22.0, 22.25, 23.0])
@pytest.mark.parametrize("applied", [(_NIGHT,), (_DAY,), (_NIGHT, _DAY)], ids=["n", "d", "nd"])
def test_analysing_again_after_applying_gives_the_same_cards(
    base: float, applied: tuple[str, ...]
) -> None:
    before = _cards(ClimateHistory((ClimateTransition(_START, "heat", "heating", base),)))
    # The flat week has heating all night, so both cards are there to apply.
    assert set(_automations(before)) == {_NIGHT, _DAY}

    after = _cards(_applied(base, *(before[key] for key in applied)))

    assert {key: payload_hash(card) for key, card in after.items()} == {
        key: payload_hash(card) for key, card in before.items()
    }


# A flat 22 °C home with idle nights, as it is after applying one history card.
_AFTER_APPLYING = [((9, 21.0), (17, 22.0)), ((23, 21.0), (7, 22.0))]


@pytest.mark.parametrize("changes", _AFTER_APPLYING, ids=["day", "night"])
def test_the_time_of_the_scan_does_not_change_the_snapshot_setback(changes: Changes) -> None:
    history = _history(changes, initial=22.0, heating=False)

    by_day = _cards(history, _scanned(21.0))[_NIGHT]
    by_evening = _cards(history, _scanned(22.0))[_NIGHT]

    assert _automations({_NIGHT: by_day}) == {_NIGHT: [("23:00:00", 21.0), ("07:00:00", 22.0)]}
    assert payload_hash(by_day) == payload_hash(by_evening)
    assert "median heating setpoint" in by_day.summary
    assert "scan time" not in by_day.summary


def test_the_snapshot_setback_matches_the_history_card() -> None:
    idle = _cards(_history((), initial=22.0, heating=False), _scanned(21.0))[_NIGHT]
    heated = _cards(_history((), initial=22.0))[_NIGHT]

    assert payload_hash(idle) == payload_hash(heated)


def test_history_without_an_evening_setpoint_gets_no_snapshot_setback() -> None:
    off = ClimateHistory((ClimateTransition(_START, "off", "off", None),))

    assert _NIGHT not in _cards(off, _scanned(22.0))


def _snapshot_cards(
    history: ClimateHistory, history_read: tuple[str, ...] | None
) -> list[str]:
    """Night cards without a heating finding. The demo scan reads 21 °C."""
    proposals = build_proposals(
        demo_home_inventory(),
        [],
        DEMO_TARIFF,
        language="en",
        setpoint_limits=setpoint_limits({_ENTITY: history}, DEMO_END),
        history_read=history_read,
    )
    return [item.id for item in proposals if item.id == _NIGHT]


@pytest.mark.parametrize(
    ("history_read", "expected"),
    [((_ENTITY,), [_NIGHT]), (None, [_NIGHT]), ((), []), (("climate.other",), [])],
)
def test_the_scan_setback_needs_the_history_to_have_been_read(
    history_read: tuple[str, ...] | None, expected: list[str]
) -> None:
    assert _snapshot_cards(ClimateHistory(), history_read) == expected


def test_a_history_cut_inside_the_window_is_never_safe() -> None:
    whole = _history((), initial=21.0, heating=False)
    assert _snapshot_cards(whole, (_ENTITY,)) == [_NIGHT]

    # Cut shortly after the window opened: every span would still be 80 % known.
    cut = _START + timedelta(minutes=30)
    rows = (ClimateTransition(cut, "heat", "idle", 21.0),)
    truncated = ClimateHistory(rows, truncated_before=cut)

    assert setpoint_limits({_ENTITY: truncated}, DEMO_END) == {_ENTITY: {}}
    assert _snapshot_cards(truncated, (_ENTITY,)) == []
    empty = ClimateHistory(truncated_before=cut)
    assert _snapshot_cards(empty, (_ENTITY,)) == []
