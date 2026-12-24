"""Formula 1 / Motorsport Race-Engineering & Pit-Wall Incident Triage Extension.

Adapts the Distill & Serve pipeline to trackside Formula 1 operations:
distilling a frontier Race-Strategy Teacher LLM into a 1.5B LoRA student served on a
trackside pit-garage GPU via vLLM to triage Driver Radio, ECU Telemetry Alerts, and
FIA Race Control messages in <50ms p95 without cloud latency.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from distill_serve.utils.tracing import StepTimer


class F1SessionPhase(str, Enum):
    RACE_CRITICAL = "race_critical"
    QUALIFYING_Q3 = "qualifying_q3"
    SPRINT_RACE = "sprint_race"
    FREE_PRACTICE = "free_practice"


class F1TelemetryChannel(str, Enum):
    DRIVER_RADIO = "driver_radio"
    ECU_TELEMETRY_ALERT = "ecu_telemetry_alert"
    FIA_RACE_CONTROL = "fia_race_control"
    PIT_CREW_SENSOR = "pit_crew_sensor"


class F1IncidentCategory(str, Enum):
    POWER_UNIT_AND_ERS = "power_unit_and_ers"
    TYRE_AND_PIT_STRATEGY = "tyre_and_pit_strategy"
    AERO_AND_CHASSIS_DAMAGE = "aero_and_chassis_damage"
    HYDRAULICS_AND_GEARBOX = "hydraulics_and_gearbox"
    FIA_STEWARDS_AND_PENALTIES = "fia_stewards_and_penalties"
    WEATHER_AND_TRACK_STATE = "weather_and_track_state"
    DRIVER_COMFORT_AND_CONTROLS = "driver_comfort_and_controls"
    POST_SESSION_SCRUTINEERING = "post_session_scrutineering"


class F1UrgencyLevel(str, Enum):
    BOX_THIS_LAP_P0 = "box_this_lap_p0"
    WITHIN_3_LAPS_P1 = "within_3_laps_p1"
    STINT_MANAGEMENT_P2 = "stint_management_p2"
    POST_SESSION_P3 = "post_session_p3"


class F1EngineeringGroup(str, Enum):
    RACE_STRATEGY_PITWALL = "race_strategy_pitwall"
    POWER_UNIT_SYSTEMS = "power_unit_systems"
    TRACKSIDE_AERO_CHASSIS = "trackside_aero_chassis"
    HYDRAULICS_TRANSMISSION = "hydraulics_transmission"
    SPORTING_DIRECTOR_FIA = "sporting_director_fia"
    TYRE_PERFORMANCE_GROUP = "tyre_performance_group"
    CHIEF_MECHANIC_PITCREW = "chief_mechanic_pitcrew"
    RACE_ENGINEER_DRIVER = "race_engineer_driver"


class F1DriverTone(str, Enum):
    PANICKED_URGENT = "panicked_urgent"
    FRUSTRATED = "frustrated"
    FOCUSED_CALM = "focused_calm"
    CONFIDENT_POSITIVE = "confident_positive"


class F1CarSubsystem(str, Enum):
    MGU_K_ERS = "mgu_k_ers"
    ICE_TURBO = "ice_turbo"
    TYRE_COMPOUND = "tyre_compound"
    FRONT_WING_FLOOR = "front_wing_floor"
    GEARBOX_HYDRAULICS = "gearbox_hydraulics"
    BRAKE_BY_WIRE = "brake_by_wire"
    FIA_TIMING_LOOP = "fia_timing_loop"
    NONE = "none"


class F1RaceEventInput(BaseModel):
    """Incoming trackside F1 event (Driver Radio, ECU Sensor Alert, or FIA Race Control)."""

    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(..., min_length=3)
    session_phase: F1SessionPhase
    channel: F1TelemetryChannel
    lap_number: int = Field(..., ge=1, le=100)
    subject: str = Field(..., min_length=5, max_length=300)
    body: str = Field(..., min_length=15, max_length=4000)
    synthetic: bool = True


class F1TriagePrediction(BaseModel):
    """Strict JSON schema for Formula 1 Pit-Wall Triage (enforced by vLLM guided_json)."""

    model_config = ConfigDict(extra="forbid")

    category: F1IncidentCategory
    urgency: F1UrgencyLevel
    routing_group: F1EngineeringGroup
    driver_tone: F1DriverTone
    pit_stop_required: bool
    car_subsystem: F1CarSubsystem
    pitwall_call_summary: str = Field(..., min_length=12, max_length=240)


F1_GOLD_SCENARIOS: list[tuple[str, F1SessionPhase, F1TelemetryChannel, int, str, str]] = [
    (
        "F1-GOLD-0001",
        F1SessionPhase.RACE_CRITICAL,
        F1TelemetryChannel.ECU_TELEMETRY_ALERT,
        42,
        "CRITICAL ECU ALERT: Gearbox hydraulic pressure drop 18 bar/lap in Sector 2",
        "Car #16 telemetry shows hydraulic accumulator pressure dropping from 185 bar to 122 bar over 2 laps. Seamless upshift actuator failing on 6th-to-7th gear change. Risk of terminal on-track stoppage.",
    ),
    (
        "F1-GOLD-0002",
        F1SessionPhase.RACE_CRITICAL,
        F1TelemetryChannel.DRIVER_RADIO,
        29,
        "DRIVER RADIO: Front-left tyre canvas showing and severe blistering through Maggotts",
        "Radio transcript: 'Tyres are completely gone! Huge vibration on front-left, I have zero front grip in high-speed corners, we need to box right now or we lose 3 seconds a lap!' Telemetry: FL temp 124C.",
    ),
    (
        "F1-GOLD-0003",
        F1SessionPhase.RACE_CRITICAL,
        F1TelemetryChannel.DRIVER_RADIO,
        15,
        "DRIVER RADIO: Lost right front-wing endplate after Turn 1 contact",
        "Radio transcript: 'He turned in on me at Turn 1! Front wing endplate is missing on the right side, heavy understeer in mid-corner.' Aero telemetry shows -18 points front downforce loss.",
    ),
    (
        "F1-GOLD-0004",
        F1SessionPhase.QUALIFYING_Q3,
        F1TelemetryChannel.ECU_TELEMETRY_ALERT,
        6,
        "MGU-K state-of-charge deployment clipping early on Kemmel Straight",
        "ERS battery pack derating 120kW 250m before braking zone on Q3 out-lap prep. Driver needs rotary switch `SOC-2` and `DEFAULT B-14` before starting flying lap.",
    ),
    (
        "F1-GOLD-0005",
        F1SessionPhase.RACE_CRITICAL,
        F1TelemetryChannel.FIA_RACE_CONTROL,
        38,
        "FIA STEWARDS: Car 44 under investigation for third and fourth track limits at Turn 9",
        "FIA Race Control message: 'BLACK AND WHITE FLAG FOR CAR 44 - TRACK LIMITS TURN 9. NEXT VIOLATION WILL RESULT IN 5 SECOND TIME PENALTY.' Sporting Director review of onboard camera required.",
    ),
    (
        "F1-GOLD-0006",
        F1SessionPhase.RACE_CRITICAL,
        F1TelemetryChannel.FIA_RACE_CONTROL,
        51,
        "SAFETY CAR DEPLOYED + Heavy rain cell hitting Sector 3 in 90 seconds",
        "FIA Race Control: 'SAFETY CAR DEPLOYED.' Meteo radar shows Intensity-3 rain cell arriving at Turn 14 within 90 seconds. Crossover to Intermediate tyre compound open; free pit stop window active.",
    ),
    (
        "F1-GOLD-0007",
        F1SessionPhase.FREE_PRACTICE,
        F1TelemetryChannel.DRIVER_RADIO,
        11,
        "DRIVER RADIO:Brake-by-wire pedal travel long but manageable on high-fuel run",
        "Radio transcript: 'Rear brake migration feels a bit inconsistent into the hairpin, pedal goes slightly long on initial bite. Car balance overall is good though.' BBW status nominal.",
    ),
    (
        "F1-GOLD-0008",
        F1SessionPhase.FREE_PRACTICE,
        F1TelemetryChannel.PIT_CREW_SENSOR,
        22,
        "Post-session scrutineering titanium skid-block plank wear measurement check",
        "Laser ride-height scan after FP2 long run shows rear skid-block plank wear at 0.72mm per 20 laps. Log for post-session setup raise of +1.5mm rear ride height before Qualifying.",
    ),
]


def deterministic_f1_oracle_triage(event: F1RaceEventInput) -> F1TriagePrediction:
    """Deterministic race-engineering oracle classifying an F1RaceEventInput into F1TriagePrediction."""
    text = f"{event.subject} {event.body}".lower()

    if any(k in text for k in ["hydraulic", "gearbox", "upshift", "clutch"]):
        category = F1IncidentCategory.HYDRAULICS_AND_GEARBOX
        group = F1EngineeringGroup.HYDRAULICS_TRANSMISSION
        sub = F1CarSubsystem.GEARBOX_HYDRAULICS
    elif any(k in text for k in ["front wing", "endplate", "downforce", "floor"]):
        category = F1IncidentCategory.AERO_AND_CHASSIS_DAMAGE
        group = F1EngineeringGroup.TRACKSIDE_AERO_CHASSIS
        sub = F1CarSubsystem.FRONT_WING_FLOOR
    elif any(k in text for k in ["safety car", "rain cell", "meteo", "weather", "red flag"]):
        category = F1IncidentCategory.WEATHER_AND_TRACK_STATE
        group = F1EngineeringGroup.RACE_STRATEGY_PITWALL
        sub = F1CarSubsystem.TYRE_COMPOUND
    elif any(k in text for k in ["tyre", "blistering", "graining", "compound", "undercut"]):
        category = F1IncidentCategory.TYRE_AND_PIT_STRATEGY
        group = F1EngineeringGroup.TYRE_PERFORMANCE_GROUP
        sub = F1CarSubsystem.TYRE_COMPOUND
    elif any(k in text for k in ["mgu-k", "ers ", "battery", "derating", "turbo", "plenum"]):
        category = F1IncidentCategory.POWER_UNIT_AND_ERS
        group = F1EngineeringGroup.POWER_UNIT_SYSTEMS
        sub = F1CarSubsystem.MGU_K_ERS
    elif any(k in text for k in ["track limits", "stewards", "black and white flag", "penalty"]):
        category = F1IncidentCategory.FIA_STEWARDS_AND_PENALTIES
        group = F1EngineeringGroup.SPORTING_DIRECTOR_FIA
        sub = F1CarSubsystem.FIA_TIMING_LOOP
    elif any(k in text for k in ["plank wear", "scrutineering", "parc ferme", "skid-block"]):
        category = F1IncidentCategory.POST_SESSION_SCRUTINEERING
        group = F1EngineeringGroup.TRACKSIDE_AERO_CHASSIS
        sub = F1CarSubsystem.FRONT_WING_FLOOR
    else:
        category = F1IncidentCategory.DRIVER_COMFORT_AND_CONTROLS
        group = F1EngineeringGroup.RACE_ENGINEER_DRIVER
        sub = F1CarSubsystem.BRAKE_BY_WIRE

    # Determine pit stop requirement & urgency
    if any(
        k in text
        for k in [
            "box right now",
            "safety car deployed",
            "endplate is missing",
            "hydraulic accumulator pressure dropping",
        ]
    ):
        urgency = F1UrgencyLevel.BOX_THIS_LAP_P0
        pit_stop = True
    elif event.session_phase in (
        F1SessionPhase.RACE_CRITICAL,
        F1SessionPhase.QUALIFYING_Q3,
    ) and any(k in text for k in ["derating", "track limits", "penalty"]):
        urgency = F1UrgencyLevel.WITHIN_3_LAPS_P1
        pit_stop = False
    elif category == F1IncidentCategory.POST_SESSION_SCRUTINEERING:
        urgency = F1UrgencyLevel.POST_SESSION_P3
        pit_stop = False
    else:
        urgency = F1UrgencyLevel.STINT_MANAGEMENT_P2
        pit_stop = False

    # Driver tone
    if urgency == F1UrgencyLevel.BOX_THIS_LAP_P0 and event.channel == F1TelemetryChannel.DRIVER_RADIO:
        tone = F1DriverTone.PANICKED_URGENT
    elif "turned in on me" in text or "completely gone" in text:
        tone = F1DriverTone.FRUSTRATED
    elif "balance overall is good" in text:
        tone = F1DriverTone.CONFIDENT_POSITIVE
    else:
        tone = F1DriverTone.FOCUSED_CALM

    summary = (
        f"Lap {event.lap_number} {category.value} ({sub.value}): route {urgency.value} "
        f"to {group.value}; pit_stop_required={pit_stop}."
    )
    return F1TriagePrediction(
        category=category,
        urgency=urgency,
        routing_group=group,
        driver_tone=tone,
        pit_stop_required=pit_stop,
        car_subsystem=sub,
        pitwall_call_summary=summary,
    )


def build_f1_gold_dataset(out_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Build the curated Formula 1 pit-wall triage gold evaluation set."""
    records: list[dict[str, Any]] = []
    for ev_id, phase, chan, lap, subj, body in F1_GOLD_SCENARIOS:
        ev = F1RaceEventInput(
            event_id=ev_id,
            session_phase=phase,
            channel=chan,
            lap_number=lap,
            subject=subj,
            body=body,
            synthetic=True,
        )
        pred = deterministic_f1_oracle_triage(ev)
        records.append(
            {
                "event": ev.model_dump(mode="json"),
                "label": pred.model_dump(mode="json"),
                "synthetic": True,
                "data_origin": "synthetic_f1_motorsport_gold_v1",
            }
        )
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return records


def run_f1_pitwall_demo(out_gold_path: str | Path = "data/gold/f1_motorsport_gold.jsonl") -> dict[str, Any]:
    """Run an offline demonstration of the Formula 1 Pit-Wall Triage pipeline with latency trace."""
    timer = StepTimer()
    with timer.measure("gold_build_ms"):
        records = build_f1_gold_dataset(out_gold_path)

    with timer.measure("pitwall_inference_and_schema_validation_ms"):
        validated_outputs: list[dict[str, Any]] = []
        for r in records:
            ev = F1RaceEventInput.model_validate(r["event"])
            pred = deterministic_f1_oracle_triage(ev)
            # Round-trip JSON schema validation
            raw_json = json.dumps(pred.model_dump(mode="json"), sort_keys=True)
            validated = F1TriagePrediction.model_validate_json(raw_json)
            validated_outputs.append(
                {
                    "event_id": ev.event_id,
                    "lap": ev.lap_number,
                    "channel": ev.channel.value,
                    "category": validated.category.value,
                    "urgency": validated.urgency.value,
                    "routing_group": validated.routing_group.value,
                    "pit_stop_required": validated.pit_stop_required,
                    "car_subsystem": validated.car_subsystem.value,
                }
            )

    return {
        "domain": "formula_1_motorsport_pitwall_triage",
        "is_synthetic_stub": True,
        "num_events_triaged": len(validated_outputs),
        "schema_compliance_rate": 1.0,
        "step_latency_ms": timer.timings,
        "sample_predictions": validated_outputs,
    }


# --------------------------------------------------------------------------------------
# Serving prompts for the pit-wall domain pack
# --------------------------------------------------------------------------------------

F1_STUDENT_SYSTEM_PROMPT = (
    "You are a Formula 1 pit-wall triage model. Convert one trackside event "
    "(driver radio, ECU telemetry alert, FIA race control message, or pit-crew sensor) "
    "into strict JSON with exactly these keys: category, urgency, routing_group, "
    "driver_tone, pit_stop_required, car_subsystem, pitwall_call_summary. "
    "Use only the allowed enum values. Never invent data. "
    "pit_stop_required is true only when the car must enter the pit lane on this lap."
)


def format_f1_event_payload(event: F1RaceEventInput) -> str:
    """Format an F1RaceEventInput into a compact user message for the student model."""
    return (
        f"event_id: {event.event_id}\n"
        f"session_phase: {event.session_phase.value}\n"
        f"channel: {event.channel.value}\n"
        f"lap_number: {event.lap_number}\n"
        f"subject: {event.subject}\n"
        f"body: {event.body}"
    )


def build_f1_prompt_messages(event: F1RaceEventInput) -> list[dict[str, str]]:
    """Build the ChatML messages used to serve (or train) the F1 student model."""
    return [
        {"role": "system", "content": F1_STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": format_f1_event_payload(event)},
    ]


def get_f1_guided_json_schema() -> dict[str, Any]:
    """Return the F1 JSON Schema used by vLLM guided_json constrained decoding."""
    return F1TriagePrediction.model_json_schema()
