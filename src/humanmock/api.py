"""The HTTP API.

Create a session, step it forward with doses and exposures, read the body back,
and reset or fork it. Or run an experiment, which tries many treatments side by side
on copies of the same people. Start it with: humanmock serve
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, create_model

from humanmock import __version__
from humanmock.engine import Simulator
from humanmock.chemistry import FEASIBILITY, LIBRARY, check_compound, library_listing, nearest_compounds
from humanmock.knowledge import ACTION_DEFAULTS, ACTION_LIMITS, BASE_DRUG_FIELDS, KNOWLEDGE, SPARE_DRUG_SLOTS
from humanmock.model import MEASUREMENTS, PUBLIC_OBSERVABLES, describe_body, trainable_groups
from humanmock.population import PatientError
from humanmock.sessions import ModelMismatch, SessionManager, SessionNotFound, SessionStore, StepNotFound


UI_FOLDER = Path(__file__).parent / "ui"


class Strict(BaseModel):
    # An unknown field is rejected, so a misspelled parameter never silently becomes a default.
    model_config = ConfigDict(extra="forbid")


def _patient_fields() -> dict[str, Any]:
    """Patient parameters come from physiology.yaml, so adding one there adds it here."""
    fields: dict[str, Any] = {}
    for name, entry in KNOWLEDGE.patient.items():
        if name == "sex_female":
            fields["sex"] = (Literal["male", "female"] | None, Field(None))
        else:
            fields[name] = (float | None, Field(None, description=entry["note"]))
    fields["allergies"] = (list[str], Field(default_factory=list))
    return fields


Patient = create_model(
    "Patient",
    __base__=Strict,
    __doc__="Every field is optional. Anything left out is sampled from similar people.",
    **_patient_fields(),
)


class Condition(Strict):
    name: str
    days_since_symptom_onset: float = Field(1.0, ge=0, le=30, description="For an infection.")
    severity: float = Field(0.5, ge=0, le=1, description="For a lasting condition, from 0 for mild to 1 for severe.")


class Action(Strict):
    """What a compound does to one molecular target.

    Reversible binding holds the target down while the drug is there: give an effect and
    a potency. Irreversible binding destroys it, and the body has to make more: give
    k_inact instead. A compound may do both.
    """

    effect: float = Field(
        ACTION_DEFAULTS["effect"],
        ge=ACTION_LIMITS["effect"][0],
        le=ACTION_LIMITS["effect"][1],
        description="Change in the activity of the target at a saturating level, by reversible binding. "
        "Minus 1 blocks it, 0 does nothing, and plus 1 doubles it.",
    )
    ec50: float | None = Field(
        None,
        ge=ACTION_LIMITS["ec50"][0],
        le=ACTION_LIMITS["ec50"][1],
        description="Unbound level in mg per litre that gives half of the effect.",
    )
    ec50_nm: float | None = Field(
        None,
        ge=ACTION_LIMITS["ec50_nm"][0],
        le=ACTION_LIMITS["ec50_nm"][1],
        description="The same potency in nanomolar, which is how a laboratory reports it. Needs mw_g_per_mol.",
    )
    hill: float | None = Field(
        None, ge=ACTION_LIMITS["hill"][0], le=ACTION_LIMITS["hill"][1], description="Steepness."
    )
    k_inact: float | None = Field(
        None,
        ge=ACTION_LIMITS["k_inact"][0],
        le=ACTION_LIMITS["k_inact"][1],
        description="For a compound that destroys the target rather than holding it down: how fast, per hour "
        "for each mg per litre of free drug. Its effect then lasts until the body remakes the target.",
    )


class CustomDrug(Strict):
    """A hypothetical drug described by mechanism rather than by name."""

    name: str = Field(min_length=1, max_length=40)
    mw_g_per_mol: float | None = Field(
        None, gt=0, le=2000, description="Molecular weight. Needed to state a potency in nanomolar, and to judge whether it could be made."
    )
    logp: float | None = Field(
        None, ge=-5, le=10, description="How fat-loving the molecule is. It decides whether it crosses skin and the gut wall."
    )
    ka: float = Field(1.0, gt=0, le=20, description="Absorption rate per hour.")
    bioavailability: float = Field(1.0, gt=0, le=1)
    v_l_per_kg: float = Field(1.0, gt=0, le=50)
    cl_ref_l_h: float = Field(10.0, gt=0, le=500, description="Clearance at 70 kg in L per hour.")
    frac_renal: float = Field(0.5, ge=0, le=1)
    frac_unbound: float = Field(1.0, gt=0, le=1)
    kill_emax: float = Field(0.0, ge=0, le=20, description="Largest antibacterial kill rate per hour.")
    kill_ec50: float = Field(1.0, gt=0)
    kill_hill: float = Field(1.0, gt=0, le=8)
    reservoir_penetration: float = Field(0.0, ge=0, le=1)
    antipyretic_emax: float = Field(0.0, ge=0, le=1)
    antipyretic_ec50: float = Field(1.0, gt=0)
    analgesic_emax: float = Field(0.0, ge=0, le=1)
    analgesic_ec50: float = Field(1.0, gt=0)
    gut_rate: float = Field(0.0, ge=0, le=1)
    gut_ec50: float = Field(1.0, gt=0)
    tox_rate: float = Field(0.0, ge=0, le=5, description="Organ stress per hour that the compound causes by itself.")
    tox_ec50: float = Field(1.0, gt=0)
    scalp_ka: float = Field(0.3, gt=0, le=2, description="Rate per hour at which a dose in the scalp skin passes into the blood.")
    scalp_absorbed: float = Field(0.02, gt=0, le=1, description="Share of a dose applied to the scalp that enters the skin.")
    actions: dict[str, Action] = Field(
        default_factory=dict, description="What the compound does to each molecular target, by target name."
    )


class CreateSession(Strict):
    patient: Patient = Field(default_factory=Patient)
    conditions: list[Condition] = Field(default_factory=list)
    custom_drugs: list[CustomDrug] = Field(default_factory=list)
    library: list[str] = Field(
        default_factory=list,
        max_length=SPARE_DRUG_SLOTS,
        description="Real compounds to load by name, from GET /v1/compounds. They share the spare slots with custom_drugs.",
    )
    physiology: dict[str, float] = Field(
        default_factory=dict, description="System constants to set for this body, by name. GET /v1/design_space lists them."
    )
    people: int = Field(64, ge=1, le=512, description="How many plausible virtual people to simulate.")
    seed: int | None = None
    include_internal: bool = False


class Event(Strict):
    type: Literal["dose", "exposure"] = "dose"
    at_hours: float = Field(0.0, ge=0)
    drug: str | None = None
    dose_mg: float | None = Field(None, gt=0, le=200000)
    route: Literal["oral", "iv", "topical"] = Field("oral", description="By mouth, into a vein, or onto the scalp.")
    pathogen: str | None = None
    log10_inoculum: float | None = Field(None, ge=0, le=9)
    repeat: int = Field(1, ge=1, le=4000, description="How many doses in all. A year of eight-hourly dosing is about 1100.")
    every_hours: float | None = Field(None, gt=0)


class Step(Strict):
    duration: str | float = Field(description="A number of hours, or text such as 30m, 8h, or 3d.")
    events: list[Event] = Field(default_factory=list)
    include_internal: bool = False


class Arm(Strict):
    """One treatment to try: its own hypothetical compounds, and when they are given."""

    name: str = Field(min_length=1, max_length=60)
    compounds: list[CustomDrug] = Field(default_factory=list, max_length=SPARE_DRUG_SLOTS)
    library: list[str] = Field(
        default_factory=list,
        max_length=SPARE_DRUG_SLOTS,
        description="Real compounds to load by name, from GET /v1/compounds.",
    )
    events: list[Event] = Field(default_factory=list)


class Objective(Strict):
    """How to turn the measurements of an arm into one score, where higher is better."""

    weights: dict[str, float] = Field(
        default_factory=dict, description="A weight per measurement. Use a negative weight for something to keep low."
    )
    stay_close: dict[str, float] = Field(
        default_factory=dict,
        description="A weight per measurement that should stay where it is without treatment. The score loses this "
        "weight times how far each person moved from the same person in the control arm, in either direction.",
    )
    over: Literal["end", "average"] = Field("end", description="Score the end, or the average over the sampling times.")


class Experiment(Strict):
    patient: Patient = Field(default_factory=Patient)
    conditions: list[Condition] = Field(default_factory=list)
    physiology: dict[str, float] = Field(default_factory=dict)
    arms: list[Arm] = Field(min_length=1, max_length=256)
    duration: str | float = Field(description="A number of hours, or text such as 8h, 30d.")
    people: int = Field(16, ge=1, le=256, description="Virtual people per arm. Every arm gets copies of the same people.")
    seed: int | None = None
    sample_every: str | float | None = Field(None, description="How often to record the averages along the way.")
    objective: Objective | None = None
    control: bool = Field(True, description="Also run an arm named control that receives nothing.")


class Reset(Strict):
    to_step: int = Field(0, ge=0, description="Return to this step and forget everything after it.")
    new_people: bool = Field(False, description="Also draw new virtual people for the same description.")
    seed: int | None = None


class Fork(Strict):
    from_step: int | None = Field(None, ge=0)


def _event_dicts(events: list[Event]) -> list[dict[str, Any]]:
    out = []
    for event in events:
        if event.type == "dose" and (not event.drug or event.dose_mg is None):
            raise PatientError("A dose event needs both drug and dose_mg.")
        if event.type == "exposure" and not event.pathogen:
            raise PatientError("An exposure event needs a pathogen.")
        out.append(event.model_dump(exclude_none=True))
    return out


def create_app(simulator: Simulator | None = None, database: str | Path | None = None) -> FastAPI:
    if simulator is None:
        checkpoint = os.environ.get("HUMANMOCK_CHECKPOINT")
        if checkpoint:
            from humanmock.checkpoint import load_simulator

            simulator = load_simulator(checkpoint)
        else:
            simulator = Simulator()
    database = database or os.environ.get("HUMANMOCK_DB", "var/sessions.db")
    manager = SessionManager(simulator, SessionStore(database))

    app = FastAPI(
        title="humanmock",
        version=__version__,
        description="An open research simulator of human body behaviour. It is not a medical tool.",
    )

    def guarded(call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except SessionNotFound:
            raise HTTPException(404, "Session not found.") from None
        except StepNotFound as exc:
            raise HTTPException(404, f"Step {exc.args[0]} does not exist in this session.") from None
        except ModelMismatch as exc:
            raise HTTPException(409, str(exc)) from None
        except PatientError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/healthz")
    def health():
        return {"status": "ok", "model": simulator.model_id}

    @app.get("/v1/catalog")
    def catalog():
        """Lists what can be simulated, for people and for agents discovering the API."""
        drugs = {
            n: {
                "label": KNOWLEDGE.drug_meta(n)["label"],
                "max_single_dose_mg": KNOWLEDGE.drug_meta(n).get("max_single_dose_mg"),
                "max_daily_dose_mg": KNOWLEDGE.drug_meta(n).get("max_daily_dose_mg"),
                "sources": KNOWLEDGE.drug_meta(n).get("sources", {}),
            }
            for n in KNOWLEDGE.drug_names
        }
        conditions = {n: KNOWLEDGE.raw["pathogens"][n]["label"] for n in KNOWLEDGE.path_names}
        conditions.update({n: entry["label"] for n, entry in KNOWLEDGE.conditions.items()})
        return {
            "drugs": drugs,
            "conditions": conditions,
            "observables": PUBLIC_OBSERVABLES,
            "patient_parameters": [f for f in Patient.model_fields if f != "allergies"],
            "patient": {name: entry for name, entry in KNOWLEDGE.patient.items() if name != "sex_female"},
            "custom_drug_parameters": list(BASE_DRUG_FIELDS),
            "targets": {n: entry["label"] for n, entry in KNOWLEDGE.targets.items()},
            "lasting_conditions": list(KNOWLEDGE.conditions),
            "organs": describe_body(),
        }

    @app.get("/v1/compounds")
    def compounds():
        """Every compound that can be given, including real ones to try before inventing anything."""
        return {
            "compounds": library_listing(),
            "note": "status is about the compound itself, never about using it for hair. Several are approved for "
            "something else, and the values describing them have not been re-verified.",
            "how_to_use": "Name one under library in a session or an arm, and give it with its typical_dose_mg and "
            "typical_every_hours on one of its routes.",
        }

    @app.post("/v1/compounds/judge")
    def judge_compound(body: CustomDrug):
        """Asks of a described compound: could anyone make it, and does something like it already exist?

        This takes no simulation. It is meant to be called on whatever a search comes up
        with, before anyone takes the result seriously.
        """
        spec = body.model_dump(exclude_none=True)
        return {
            "feasibility": check_compound(spec).as_dict(),
            "nearest_real_compounds": nearest_compounds(spec),
            "note": "Closeness compares what the compounds do to each target, on a log scale of potency. A small "
            "number means a real compound already does much the same thing.",
        }

    @app.get("/v1/design_space")
    def design_space():
        """Everything a caller or a search can set, with its limits, for agents discovering the API."""

        def limits(model: type[BaseModel]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name, spec in model.model_json_schema()["properties"].items():
                number = next((one for one in spec.get("anyOf", [spec]) if one.get("type") == "number"), None)
                if number is None:
                    continue
                out[name] = {
                    "default": spec.get("default"),
                    "min": number.get("minimum", number.get("exclusiveMinimum")),
                    "max": number.get("maximum", number.get("exclusiveMaximum")),
                    "note": spec.get("description", ""),
                }
            return out

        return {
            "compound": {
                "parameters": limits(CustomDrug),
                "action": limits(Action),
                "note": "A compound is its parameters plus an action on any number of targets. An arm or a session "
                f"can define up to {SPARE_DRUG_SLOTS} compounds.",
            },
            "targets": {
                name: {"label": entry["label"], "note": entry["note"], "source": entry["source"]}
                for name, entry in KNOWLEDGE.targets.items()
            },
            "routes": {"oral": "by mouth", "iv": "into a vein", "topical": "onto the scalp"},
            "physiology": {
                name: {"value": float(KNOWLEDGE.sys_values[i]), **{k: KNOWLEDGE.raw["system"][name][k] for k in ("note", "source")}}
                for i, name in enumerate(KNOWLEDGE.sys_names)
            },
            "conditions": {
                **{n: {"label": KNOWLEDGE.raw["pathogens"][n]["label"], "kind": "infection"} for n in KNOWLEDGE.path_names},
                **{n: {"label": entry["label"], "kind": "lasting", "note": entry["note"]} for n, entry in KNOWLEDGE.conditions.items()},
            },
            "measurements": {m.name: {"label": m.title, "unit": m.unit} for m in MEASUREMENTS if m.public},
            "known_drugs": list(KNOWLEDGE.drug_names),
            "library": sorted(LIBRARY),
            "feasibility": {
                **FEASIBILITY,
                "note": "Where real small molecules live. A compound outside this is reported as one nobody could "
                "make, and the simulation still runs. Potencies are judged in nanomolar, which needs mw_g_per_mol.",
            },
        }

    @app.get("/v1/model")
    def model():
        return {
            "id": simulator.model_id,
            "status": simulator.meta.get("status"),
            "ensemble_size": len(simulator.members),
            "trainable_parameters": trainable_groups(simulator.members[0]),
            "details": {k: v for k, v in simulator.meta.items() if k not in ("status", "model_id")},
        }

    @app.post("/v1/sessions", status_code=201)
    def create_session(body: CreateSession):
        spec = {
            "patient": body.patient.model_dump(exclude_none=True),
            "conditions": [c.model_dump() for c in body.conditions],
            "custom_drugs": [d.model_dump(exclude_none=True) for d in body.custom_drugs],
            "library": body.library,
            "physiology": body.physiology,
        }
        return guarded(manager.create, spec, body.people, body.seed, body.include_internal)

    @app.post("/v1/experiments")
    def run_experiment(body: Experiment):
        """Tries many treatments side by side on copies of the same people, and scores each one."""
        spec = {
            "patient": body.patient.model_dump(exclude_none=True),
            "conditions": [c.model_dump() for c in body.conditions],
            "physiology": body.physiology,
        }
        arms = [
            {
                "name": arm.name,
                "compounds": [d.model_dump(exclude_none=True) for d in arm.compounds],
                "library": arm.library,
                "events": guarded(_event_dicts, arm.events),
            }
            for arm in body.arms
        ]
        objective = body.objective
        return guarded(
            manager.experiment,
            spec,
            arms,
            body.duration,
            body.people,
            body.seed,
            body.sample_every,
            objective.weights if objective else None,
            bool(objective and objective.over == "average"),
            body.control,
            objective.stay_close if objective else None,
        )

    @app.get("/v1/sessions")
    def list_sessions():
        return {"sessions": manager.store.list_ids()}

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str, include_internal: bool = False):
        return guarded(manager.current, session_id, include_internal)

    @app.post("/v1/sessions/{session_id}/step")
    def step_session(session_id: str, body: Step):
        return guarded(manager.step, session_id, body.duration, guarded(_event_dicts, body.events), body.include_internal)

    @app.post("/v1/sessions/{session_id}/reset")
    def reset_session(session_id: str, body: Reset | None = None):
        body = body or Reset()
        return guarded(manager.reset, session_id, body.to_step, body.new_people, body.seed)

    @app.post("/v1/sessions/{session_id}/fork", status_code=201)
    def fork_session(session_id: str, body: Fork | None = None):
        body = body or Fork()
        return guarded(manager.fork, session_id, body.from_step)

    @app.get("/v1/sessions/{session_id}/history")
    def session_history(session_id: str):
        guarded(manager.store.meta, session_id)
        return {"session_id": session_id, "steps": manager.store.history(session_id)}

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str):
        guarded(manager.store.delete, session_id)

    # The web page comes last, so it never hides an API route.
    app.mount("/", StaticFiles(directory=UI_FOLDER, html=True), name="ui")
    return app
