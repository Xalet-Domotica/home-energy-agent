"""English and Spanish wording for generated proposals.

Each key holds one ``(en, es)`` pair, so a text cannot exist in one language
only. Extra cost is never worded as savings. Placeholders are filled once, so
braces inside a device name stay plain text.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

Language = Literal["en", "es"]

_INDEX: dict[Language, int] = {"en": 0, "es": 1}

_TEXT: dict[str, tuple[str, str]] = {
    # Findings
    "sensor_unavailable.title": ("{entity} is unavailable", "{entity} no está disponible"),
    "sensor_unavailable.summary": (
        "Advice stays incomplete while this sensor is missing.",
        "El consejo sigue incompleto mientras falte este sensor.",
    ),
    "sensor_unavailable.step": (
        "Restore or replace {entity} in Home Assistant.",
        "Restablece o sustituye {entity} en Home Assistant.",
    ),
    "import_data_gaps.title": (
        "Grid import readings are missing",
        "Faltan lecturas de importación de red",
    ),
    "import_data_gaps.summary": (
        "Hours without a grid import reading: {hours}. They are not counted as zero, "
        "so totals are partial.",
        "Horas sin lectura de importación de red: {hours}. No se cuentan como cero, "
        "así que los totales son parciales.",
    ),
    "import_data_gaps.step": (
        "Check the history of your grid import meter in Home Assistant.",
        "Revisa el histórico del contador de importación en Home Assistant.",
    ),
    "price_data_gaps.title": ("Price readings are missing", "Faltan lecturas de precio"),
    "price_data_gaps.summary": (
        "Hours without a price: {hours}. A missing price is not a price of zero, "
        "so cost for those hours is incomplete.",
        "Horas sin precio: {hours}. Un precio ausente no es un precio de cero, "
        "así que el coste de esas horas queda incompleto.",
    ),
    "price_data_gaps.step": (
        "Check the history of your price sensor in Home Assistant.",
        "Revisa el histórico del sensor de precio en Home Assistant.",
    ),
    "high_overnight_baseload.title": (
        "Extra overnight electricity cost on {date}",
        "Coste extra de electricidad nocturna el {date}",
    ),
    "high_overnight_baseload.summary": (
        "Use between 01:00 and 05:00 was well above your usual night. "
        "This is extra electricity cost, not savings.",
        "El consumo entre las 01:00 y las 05:00 fue muy superior al de una noche habitual. "
        "Es un coste extra de electricidad, no un ahorro.",
    ),
    "high_overnight_baseload.check": (
        "Check whether something was running on purpose that night, such as an EV charger, "
        "water heater or heat pump.",
        "Comprueba si había algo encendido a propósito esa noche, como un cargador de VE, "
        "un termo o una bomba de calor.",
    ),
    "high_overnight_baseload.check_without_ev": (
        "The EV charger does not explain the remaining overnight cost. Check whether a "
        "water heater, heat pump or other load was running on purpose.",
        "El cargador del VE no explica el coste nocturno restante. Comprueba si un termo, "
        "una bomba de calor u otra carga estaba encendida a propósito.",
    ),
    "high_overnight_baseload.act": (
        "If it was not intentional, turn that load off or move it.",
        "Si no era intencionado, apaga o desplaza esa carga.",
    ),
    "ev_charging_expensive_hours.title": (
        "EV charged from the grid during expensive hours",
        "El VE cargó de la red en horas caras",
    ),
    "ev_charging_expensive_hours.summary": (
        "The euro figure is potential savings if that charging moves to the cheapest price, "
        "not money already saved. Do not add it to other EV charging figures: they can "
        "cover the same energy.",
        "El importe es un ahorro potencial si esa carga pasa al precio más barato, no dinero "
        "ya ahorrado. No lo sumes a otras cifras de carga del VE: pueden referirse a la "
        "misma energía.",
    ),
    "ev_charging_expensive_hours.step": (
        "Schedule charging for the cheapest tariff hours.",
        "Programa la carga en las horas más baratas de la tarifa.",
    ),
    "ev_charging_vs_surplus.title": (
        "EV charging could have used exported solar",
        "La carga del VE podría haber usado el excedente solar",
    ),
    "ev_charging_vs_surplus.summary": (
        "The euro figure is potential savings compared with buying that energy from the "
        "grid, not money already saved. Do not add it to other EV charging figures: they "
        "can cover the same energy.",
        "El importe es un ahorro potencial frente a comprar esa energía de la red, no dinero "
        "ya ahorrado. No lo sumes a otras cifras de carga del VE: pueden referirse a la "
        "misma energía.",
    ),
    "ev_charging_vs_surplus.step": (
        "Charge the EV while there is solar surplus, if the car is at home.",
        "Carga el VE mientras haya excedente solar, si el coche está en casa.",
    ),
    # Open window
    "window_open_while_heating.title": (
        "Window open while the heating is on",
        "Ventana abierta con la calefacción en marcha",
    ),
    "window_open_while_heating.summary": (
        "A window was open while heating was running at scan time. We cannot tell whether "
        "the window is in the heated room.",
        "Había una ventana abierta mientras la calefacción funcionaba al hacer el análisis. "
        "No podemos saber si la ventana está en la habitación calentada.",
    ),
    "window_open_while_heating.step": (
        "Close {name} if it lets heat out of a heated room.",
        "Cierra {name} si deja escapar el calor de una habitación calentada.",
    ),
    # Night setback
    "climate_night_setback.title": (
        "Night setback for {name}",
        "Reducción nocturna para {name}",
    ),
    "climate_night_setback.summary": (
        "Two automations: lower {name} to {target} °C at {night} and put it back to "
        "{current} °C at {morning}. The times and the {delta} °C step are template defaults. "
        "{current} °C is the setpoint seen at scan time.",
        "Dos automatizaciones: bajar {name} a {target} °C a las {night} y devolverlo a "
        "{current} °C a las {morning}. Las horas y el paso de {delta} °C son valores de "
        "plantilla. {current} °C es la consigna leída durante el análisis.",
    ),
    "climate_night_setback.step_review": (
        "Adjust the times and temperatures for {name} to suit your home. If you change the "
        "usual setpoint, update the morning value too.",
        "Ajusta las horas y temperaturas de {name} a tu casa. Si cambias la consigna "
        "habitual, actualiza también el valor de la mañana.",
    ),
    "climate_night_setback.step_setpoint": (
        "Check that {current} °C is your usual daytime setpoint, especially if the analysis "
        "ran at night or while a schedule was active.",
        "Comprueba que {current} °C sea tu consigna diurna habitual, sobre todo si el análisis "
        "se hizo de noche o con un horario activo.",
    ),
    "climate_night_setback.step_conflicts": (
        "Check that no existing schedule or automation already controls it.",
        "Comprueba que ningún horario o automatización existente lo controle ya.",
    ),
    "climate_night_setback.step_paste": (
        "To use it, either approve it here, if that button is shown, or copy the YAML into "
        "your Home Assistant automations. Do not do both, or you get two copies.",
        "Para usarlo, apruébalo aquí, si aparece ese botón, o copia el YAML en tus "
        "automatizaciones de Home Assistant. No hagas ambas cosas o tendrás dos copias.",
    ),
    "climate_night_setback.lower_alias": (
        "Night setback: {name}",
        "Reducción nocturna: {name}",
    ),
    "climate_night_setback.lower_description": (
        "Template default: lower by {delta} °C to {target} °C at {night}, only while in "
        "heat mode.",
        "Valor de plantilla: bajar {delta} °C, hasta {target} °C, a las {night}, solo en "
        "modo calefacción.",
    ),
    "climate_night_setback.restore_alias": (
        "Morning restore: {name}",
        "Recuperación matinal: {name}",
    ),
    "climate_night_setback.restore_description": (
        "Restore {current} °C, the setpoint seen at scan time, at {morning}, only while in "
        "heat mode.",
        "Recuperar {current} °C, la consigna leída en el análisis, a las {morning}, solo en "
        "modo calefacción.",
    ),
    # Night setback built from history
    "climate_night_history.summary": (
        "Two automations: lower {name} to {target} °C at {night} and put it back to "
        "{current} °C at {morning}, only in heat mode. It heated on {heating_nights} of "
        "{known_nights} nights. {current} °C is your median heating setpoint from 17:00 to "
        "23:00 over the last 7 days. The times are template defaults.",
        "Dos automatizaciones: bajar {name} a {target} °C a las {night} y devolverlo a "
        "{current} °C a las {morning}, solo en modo calefacción. Calentó {heating_nights} "
        "de {known_nights} noches. {current} °C es la mediana de tu consigna de calefacción "
        "de 17:00 a 23:00 en los últimos 7 días. Las horas son valores de plantilla.",
    ),
    "climate_night_history.summary_idle": (
        "Two automations: lower {name} to {target} °C at {night} and put it back to "
        "{current} °C at {morning}, only in heat mode. {current} °C is your median heating "
        "setpoint from 17:00 to 23:00 over the last 7 days. The times and the {delta} °C step "
        "are template defaults.",
        "Dos automatizaciones: bajar {name} a {target} °C a las {night} y devolverlo a "
        "{current} °C a las {morning}, solo en modo calefacción. {current} °C es la mediana de "
        "tu consigna de calefacción de 17:00 a 23:00 en los últimos 7 días. Las horas y el "
        "paso de {delta} °C son valores de plantilla.",
    ),
    "climate_night_history.step_setpoint": (
        "Check that {current} °C is your usual daytime setpoint. In the last 7 days neither "
        "step was above your setpoint at that time, which proves nothing about other weeks.",
        "Comprueba que {current} °C sea tu consigna diurna habitual. En los últimos 7 días "
        "ningún paso superó tu consigna a esa hora, lo que no prueba nada sobre otras semanas.",
    ),
    "climate_night_history.lower_alias": (
        "Night setback: {name}",
        "Reducción nocturna: {name}",
    ),
    "climate_night_history.lower_description": (
        "Set {target} °C at {night}, only while in heat mode.",
        "Poner {target} °C a las {night}, solo en modo calefacción.",
    ),
    "climate_night_history.restore_alias": (
        "Morning restore: {name}",
        "Recuperación matinal: {name}",
    ),
    "climate_night_history.restore_description": (
        "Restore {current} °C, the median evening heating setpoint, at {morning}, only "
        "while in heat mode.",
        "Recuperar {current} °C, la mediana de la consigna de la tarde, a las {morning}, solo "
        "en modo calefacción.",
    ),
    # Daytime setpoint reduction
    "climate_day_setback.title": (
        "Lower daytime setpoint for {name}",
        "Bajar la consigna diurna de {name}",
    ),
    "climate_day_setback.summary": (
        "Two automations: lower {name} to {target} °C at {lower} and put it back to "
        "{current} °C at {restore}, only in heat mode. It was set high on {high_days} of "
        "{known_days} days. {current} °C is your median heating setpoint from 17:00 to "
        "23:00. The times and the {delta} °C step are template defaults.",
        "Dos automatizaciones: bajar {name} a {target} °C a las {lower} y devolverlo a "
        "{current} °C a las {restore}, solo en modo calefacción. Tuvo una consigna alta "
        "{high_days} de {known_days} días. {current} °C es la mediana de tu consigna de "
        "calefacción de 17:00 a 23:00. Las horas y el paso de {delta} °C son valores de "
        "plantilla.",
    ),
    "climate_day_setback.step_setpoint": (
        "Check both values: {name} is set to {target} °C at {lower} and {current} °C at "
        "{restore}. In the last 7 days neither was above your setpoint at that time, which "
        "proves nothing about other weeks.",
        "Comprueba ambos valores: {name} pasa a {target} °C a las {lower} y a {current} °C "
        "a las {restore}. En los últimos 7 días ninguno superó tu consigna a esa hora, lo "
        "que no prueba nada sobre otras semanas.",
    ),
    "climate_day_setback.lower_alias": (
        "Daytime reduction: {name}",
        "Reducción diurna: {name}",
    ),
    "climate_day_setback.lower_description": (
        "Set {target} °C at {lower}, only while in heat mode.",
        "Poner {target} °C a las {lower}, solo en modo calefacción.",
    ),
    "climate_day_setback.restore_alias": (
        "Daytime restore: {name}",
        "Recuperación diurna: {name}",
    ),
    "climate_day_setback.restore_description": (
        "Restore {current} °C at {restore}, only while in heat mode.",
        "Recuperar {current} °C a las {restore}, solo en modo calefacción.",
    ),
    # Heating findings without an automation
    "overnight_heating.title": (
        "Heating overnight: {name}",
        "Calefacción por la noche: {name}",
    ),
    "overnight_heating.summary": (
        "{name} heated on {heating_nights} of {known_nights} nights. No automation is "
        "offered: it needs an available thermostat and reliable setpoints between 16 and "
        "28 °C that never raise the temperature above what the last 7 days show.",
        "{name} calentó {heating_nights} de {known_nights} noches. No se ofrece "
        "automatización: hace falta un termostato disponible y consignas fiables entre 16 "
        "y 28 °C que nunca suban la temperatura por encima de lo visto en los últimos 7 días.",
    ),
    "overnight_heating.step": (
        "Check the night schedule of {name} and lower its night setpoint if that suits "
        "your home.",
        "Revisa el horario nocturno de {name} y baja su consigna de noche si conviene a tu "
        "casa.",
    ),
    "high_daytime_setpoint.title": (
        "High daytime setpoint: {name}",
        "Consigna diurna alta: {name}",
    ),
    "high_daytime_setpoint.summary": (
        "{name} was set high on {high_days} of {known_days} days. No automation is offered: "
        "it needs an available thermostat, heating activity history and setpoints between "
        "16 and 28 °C that never raise the temperature above what the last 7 days show.",
        "{name} tuvo una consigna alta {high_days} de {known_days} días. No se ofrece "
        "automatización: hace falta un termostato disponible, historial de actividad de la "
        "calefacción y consignas entre 16 y 28 °C que nunca suban la temperatura por encima "
        "de lo visto en los últimos 7 días.",
    ),
    "high_daytime_setpoint.step": (
        "Check the daytime schedule of {name} and lower its setpoint if that suits your home.",
        "Revisa el horario diurno de {name} y baja su consigna si conviene a tu casa.",
    ),
    # Second step of both manual heating cards: the card that replaces an automation
    # must not hide that one applied before is still there.
    "heating.step_earlier": (
        "If you applied a setback for this thermostat earlier, it keeps running. Manage it "
        "from the history list (Managed by Xalet Energy).",
        "Si aplicaste antes una reducción para este termostato, sigue funcionando. "
        "Gestiónala desde la lista del historial (Gestionado por Xalet Energy).",
    ),
    # Analysis warning.
    "heating.history_unavailable": (
        "Climate history could not be read, so this analysis has no heating findings "
        "and no night setback.",
        "No se pudo leer el historial de climatización, así que este análisis no tiene "
        "hallazgos de calefacción ni reducción nocturna.",
    ),
    # Heating findings in the report. Hours, counts and setpoints only.
    "overnight_heating.report_title": (
        "{entity_id} heated on {heating_nights} of {known_nights} nights",
        "{entity_id}: calefacción en {heating_nights} de {known_nights} noches",
    ),
    "overnight_heating.report_evidence": (
        "{entity_id} heated on {heating_nights} of {known_nights} known nights in the last "
        "7 complete days, {heating_hours} h of heating on those nights.",
        "{entity_id} calentó {heating_nights} de {known_nights} noches conocidas en los "
        "últimos 7 días completos, {heating_hours} h de calefacción en esas noches.",
    ),
    "overnight_heating.report_day_setpoint": (
        "Median day setpoint: {median_day_setpoint_c} °C.",
        "Consigna mediana de día: {median_day_setpoint_c} °C.",
    ),
    "overnight_heating.report_night_setpoint": (
        "Median setpoint on those nights: {median_night_setpoint_c} °C.",
        "Consigna mediana en esas noches: {median_night_setpoint_c} °C.",
    ),
    "overnight_heating.report_action": (
        "Consider a night setback on {entity_id} if that suits your home.",
        "Valora una reducción nocturna en {entity_id} si conviene a tu casa.",
    ),
    "high_daytime_setpoint.report_title": (
        "{entity_id} was set to {median_setpoint_c} °C by day on {high_days} days",
        "{entity_id}: consigna de {median_setpoint_c} °C de día en {high_days} días",
    ),
    "high_daytime_setpoint.report_evidence": (
        "{entity_id} had a high daytime setpoint on {high_days} of {known_days} known days "
        "in the last 7 complete days, {high_hours} h in total, with a median of "
        "{median_setpoint_c} °C.",
        "{entity_id} tuvo una consigna diurna alta {high_days} de {known_days} días "
        "conocidos en los últimos 7 días completos, {high_hours} h en total, con una "
        "mediana de {median_setpoint_c} °C.",
    ),
    "high_daytime_setpoint.report_action": (
        "Consider a lower daytime setpoint on {entity_id} if that suits your home.",
        "Valora una consigna diurna más baja en {entity_id} si conviene a tu casa.",
    ),
    # The one heating sentence every summary carries, one part per finding.
    "heating.sentence": (
        "Heating in the last 7 complete days: {parts}.",
        "Calefacción en los últimos 7 días completos: {parts}.",
    ),
    "overnight_heating.sentence_part": (
        "{entity_id} ran {heating_hours} h on {heating_nights} of {known_nights} known nights",
        "{entity_id} funcionó {heating_hours} h en {heating_nights} de {known_nights} noches "
        "conocidas",
    ),
    "high_daytime_setpoint.sentence_part": (
        "{entity_id} had a high daytime setpoint for {high_hours} h on {high_days} of "
        "{known_days} known days",
        "{entity_id} tuvo una consigna diurna alta durante {high_hours} h en {high_days} de "
        "{known_days} días conocidos",
    ),
    # Total gas
    "heating.total_gas": (
        "Total gas in the last 7 days, not only heating: {gas} m³.",
        "Gas total de los últimos 7 días, no solo calefacción: {gas} m³.",
    ),
    # EV off-peak charging
    "ev_off_peak_charging.title": (
        "Charge the EV in the cheapest hours",
        "Cargar el VE en las horas más baratas",
    ),
    "ev_off_peak_charging.summary": (
        "Two automations: turn {name} on at {start} and off at {stop}, the cheapest window "
        "in your tariff.",
        "Dos automatizaciones: encender {name} a las {start} y apagarlo a las {stop}, la "
        "franja más barata de tu tarifa.",
    ),
    "ev_off_peak_charging.step_switch": (
        "First check that {name} really starts and stops charging.",
        "Primero comprueba que {name} realmente inicia y detiene la carga.",
    ),
    "ev_off_peak_charging.step_partial": (
        "Stopping at {stop} may leave the car not fully charged.",
        "Parar a las {stop} puede dejar el coche sin cargar del todo.",
    ),
    "ev_off_peak_charging.step_paste": (
        "To use it, either approve it here, if that button is shown, or copy the YAML into "
        "your Home Assistant automations. Do not do both, or you get two copies.",
        "Para usarlo, apruébalo aquí, si aparece ese botón, o copia el YAML en tus "
        "automatizaciones de Home Assistant. No hagas ambas cosas o tendrás dos copias.",
    ),
    "ev_off_peak_charging.start_alias": (
        "Start off-peak EV charging: {name}",
        "Iniciar carga del VE en horas baratas: {name}",
    ),
    "ev_off_peak_charging.start_description": (
        "Turn on at {start}, the start of the cheapest tariff window.",
        "Encender a las {start}, al inicio de la franja más barata de la tarifa.",
    ),
    "ev_off_peak_charging.stop_alias": (
        "Stop off-peak EV charging: {name}",
        "Detener carga del VE en horas baratas: {name}",
    ),
    "ev_off_peak_charging.stop_description": (
        "Turn off at {stop}, the end of the cheapest tariff window. The car may not be "
        "fully charged.",
        "Apagar a las {stop}, al final de la franja más barata de la tarifa. El coche puede "
        "no estar cargado del todo.",
    ),
}


def text(key: str, language: Language, /, **values: object) -> str:
    """Return the wording for ``key`` in ``language`` with ``values`` filled in."""
    return _TEXT[key][_INDEX[language]].format(**values)


def heating_report_text(
    code: str,
    part: Literal["title", "evidence", "action"],
    evidence: Mapping[str, float | int | str],
    language: Language,
) -> str:
    """Report wording for one heating finding, built only from its evidence."""
    values = _evidence_values(evidence)
    sentences = [text(f"{code}.report_{part}", language, **values)]
    if part == "evidence" and code == "overnight_heating":
        sentences += [
            text(f"{code}.report_{half}_setpoint", language, **values)
            for half in ("day", "night")
            if f"median_{half}_setpoint_c" in evidence
        ]
    return " ".join(sentences)


def heating_sentence_text(
    findings: Iterable[tuple[str, Mapping[str, float | int | str]]], language: Language
) -> str:
    """One sentence with the hours and counts of every ``(code, evidence)`` heating finding."""
    parts = [
        text(f"{code}.sentence_part", language, **_evidence_values(evidence))
        for code, evidence in findings
    ]
    return text("heating.sentence", language, parts="; ".join(parts))


def _evidence_values(evidence: Mapping[str, float | int | str]) -> dict[str, str]:
    return {
        key: f"{value:g}" if isinstance(value, float) else str(value)
        for key, value in evidence.items()
    }
