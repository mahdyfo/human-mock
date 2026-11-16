"""Loads the physiology knowledge base into plain tables the model can use.

The file is checked as it loads, so a misspelled field stops with a clear message
rather than silently becoming a default.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import yaml

SPARE_DRUG_SLOTS = 4
"""Slots kept free so a session can define hypothetical drugs."""

ACTION_FIELDS: tuple[str, ...] = ("effect", "ec50", "hill", "k_inact")
"""How a compound acts on one molecular target, as the equations use it.

effect is the change in the activity of the target at a saturating concentration. Minus
1 blocks it completely, and plus 1 doubles it. ec50 is the unbound level in mg per litre
that gives half of that, and hill is the steepness.
"""
ACTION_INPUT_FIELDS: tuple[str, ...] = ACTION_FIELDS + ("ec50_nm",)
"""What may be written down. ec50_nm states the potency in nanomolar instead, which is
how a laboratory reports it. It needs the compound's molecular weight, and is converted.

k_inact is for a compound that binds its target irreversibly and destroys it, in units
of per hour for each mg per litre of free drug. Its effect then lasts until the body
remakes the target, rather than until the drug is cleared."""
ACTION_DEFAULTS: dict[str, float] = {"effect": 0.0, "ec50": 1.0, "hill": 1.0, "k_inact": 0.0}
ACTION_LIMITS: dict[str, tuple[float, float]] = {
    "effect": (-1.0, 10.0),
    "ec50": (1e-9, 1e4),
    "hill": (0.2, 8.0),
    "ec50_nm": (1e-4, 1e8),
    "k_inact": (0.0, 1e6),
}
NANOMOLAR_TO_MG_PER_L = 1e-6
"""One nanomolar of a compound of molecular weight M is M times this, in mg per litre."""

BASE_DRUG_FIELDS: tuple[str, ...] = (
    "ka",
    "bioavailability",
    "v_l_per_kg",
    "cl_ref_l_h",
    "frac_renal",
    "frac_unbound",
    "kill_emax",
    "kill_ec50",
    "kill_hill",
    "reservoir_penetration",
    "antipyretic_emax",
    "antipyretic_ec50",
    "analgesic_emax",
    "analgesic_ec50",
    "gut_rate",
    "gut_ec50",
    "tox_rate",
    "tox_ec50",
    "scalp_ka",
    "scalp_absorbed",
)
"""How the body handles a compound, and the effects that do not go through a target."""

# Neutral values keep divisions safe for unused slots and inactive effects.
DRUG_DEFAULTS: dict[str, float] = {
    "ka": 1.0,
    "bioavailability": 1.0,
    "v_l_per_kg": 1.0,
    "cl_ref_l_h": 1.0,
    "frac_renal": 0.0,
    "frac_unbound": 1.0,
    "kill_emax": 0.0,
    "kill_ec50": 1.0,
    "kill_hill": 1.0,
    "reservoir_penetration": 0.0,
    "antipyretic_emax": 0.0,
    "antipyretic_ec50": 1.0,
    "analgesic_emax": 0.0,
    "analgesic_ec50": 1.0,
    "gut_rate": 0.0,
    "gut_ec50": 1.0,
    "tox_rate": 0.0,
    "tox_ec50": 1.0,
    "scalp_ka": 0.3,
    "scalp_absorbed": 0.02,
}

# Between-person spread applies only to these drug fields.
DRUG_IIV: dict[str, float] = {"ka": 0.3, "v_l_per_kg": 0.2, "cl_ref_l_h": 0.25}
DRUG_DETAILS = (
    "label",
    "sources",
    "max_single_dose_mg",
    "max_daily_dose_mg",
    "actions",
    "mw_g_per_mol",
    "logp",
    "about",
    "routes",
    "typical_dose_mg",
    "typical_every_hours",
)
CHEMISTRY_FIELDS = ("mw_g_per_mol", "logp")
"""What the molecule is, rather than what it does. These do not enter the equations.
They decide whether a compound could be made, and they convert a potency in nanomolar."""
CONDITION_FIELDS = ("label", "note", "source", "constants", "states")
PRIOR_KINDS = ("normal", "lognormal")
UNCITED = ("assumption", "not re-verified")


class KnowledgeError(ValueError):
    """Raised when physiology.yaml is incomplete or misspelled."""


def _read_resource(name: str) -> str:
    return resources.files("humanmock.knowledge_data").joinpath(name).read_text(encoding="utf8")


def _check_constant(path: str, entry: Any, problems: list[str]) -> None:
    for key in ("value", "iiv", "source", "note"):
        if not isinstance(entry, dict) or key not in entry:
            problems.append(f"{path} needs a {key}.")


def _did_you_mean(name: str, options: tuple[str, ...]) -> str:
    close = difflib.get_close_matches(name, options, n=1)
    return f" Did you mean {close[0]}?" if close else ""


def validate_knowledge(raw: dict[str, Any]) -> list[str]:
    """Returns every problem in the knowledge base, in plain language."""
    problems: list[str] = []
    for name, entry in raw["patient"].items():
        for key in ("center", "scale", "note"):
            if key not in entry:
                problems.append(f"patient.{name} needs a {key}.")
        if "prior" in entry:
            prior = entry["prior"]
            if len(prior) != 3 or prior[0] not in PRIOR_KINDS:
                problems.append(f"patient.{name} prior must be [normal, mean, sd] or [lognormal, log mean, log sd].")
            if "source" not in entry:
                problems.append(f"patient.{name} has a prior, so it needs a source.")
    for name, entry in raw["system"].items():
        _check_constant(f"system.{name}", entry, problems)

    fields: set[str] | None = None
    for name, pathogen in raw["pathogens"].items():
        if "label" not in pathogen:
            problems.append(f"pathogens.{name} needs a label.")
        own = {k for k, v in pathogen.items() if k != "label"}
        for field in own:
            _check_constant(f"pathogens.{name}.{field}", pathogen[field], problems)
        if fields is None:
            fields = own
        for field in sorted(fields - own):
            problems.append(f"pathogens.{name} is missing {field}, which every pathogen needs.")
        for field in sorted(own - fields):
            problems.append(f"pathogens.{name}.{field} is not a pathogen field.{_did_you_mean(field, tuple(fields))}")

    targets = tuple(raw.get("targets", {}))
    for name, entry in raw.get("targets", {}).items():
        for key in ("label", "note", "source", "recovery_h"):
            if not isinstance(entry, dict) or key not in entry:
                problems.append(f"targets.{name} needs a {key}.")
        if isinstance(entry, dict) and not float(entry.get("recovery_h", 1.0)) > 0:
            problems.append(f"targets.{name}.recovery_h must be above 0. It is how many hours the body takes to remake it.")

    known = BASE_DRUG_FIELDS + DRUG_DETAILS
    for name, drug in raw["drugs"].items():
        for key in ("label", "sources"):
            if key not in drug:
                problems.append(f"drugs.{name} needs {key}.")
        for key in drug:
            if key not in known:
                problems.append(f"drugs.{name}.{key} is not a drug field.{_did_you_mean(key, known)}")
        problems.extend(action_problems(f"drugs.{name}", drug.get("actions"), targets, drug.get("mw_g_per_mol")))

    for name, entry in raw.get("conditions", {}).items():
        if name in raw["pathogens"]:
            problems.append(f"conditions.{name} has the same name as a pathogen.")
        for key in ("label", "note", "source"):
            if key not in entry:
                problems.append(f"conditions.{name} needs a {key}.")
        for key in entry:
            if key not in CONDITION_FIELDS:
                problems.append(f"conditions.{name}.{key} is not a condition field.{_did_you_mean(key, CONDITION_FIELDS)}")
        for constant, ends in (entry.get("constants") or {}).items():
            if constant not in raw["system"]:
                problems.append(
                    f"conditions.{name} changes unknown constant {constant}.{_did_you_mean(constant, tuple(raw['system']))}"
                )
            if not _is_range(ends) or min(ends["mild"], ends["severe"]) <= 0:
                problems.append(f"conditions.{name}.constants.{constant} must be {{mild: x, severe: y}}, both above 0.")
        for state, ends in (entry.get("states") or {}).items():
            if not _is_range(ends):
                problems.append(f"conditions.{name}.states.{state} must be {{mild: x, severe: y}}.")
    return problems


def _is_range(ends: Any) -> bool:
    return isinstance(ends, dict) and set(ends) == {"mild", "severe"}


def action_problems(path: str, actions: Any, targets: tuple[str, ...], mw: Any = None) -> list[str]:
    """Checks what a compound does to molecular targets, for the knowledge base and for callers."""
    if actions is None:
        return []
    if not isinstance(actions, dict):
        return [f"{path}.actions must map a target name to its effect, and ec50 or ec50_nm."]
    problems: list[str] = []
    for target, action in actions.items():
        if target not in targets:
            problems.append(
                f"{path} acts on unknown target {target}.{_did_you_mean(target, targets)} "
                f"Known targets are {', '.join(targets)}."
            )
            continue
        if not isinstance(action, dict) or (action.get("effect") is None and action.get("k_inact") is None):
            problems.append(
                f"{path}.actions.{target} needs an effect, for reversible binding, or a k_inact, for a compound "
                "that destroys the target."
            )
            continue
        for key, value in action.items():
            if key not in ACTION_INPUT_FIELDS:
                problems.append(
                    f"{path}.actions.{target}.{key} is not an action field.{_did_you_mean(key, ACTION_INPUT_FIELDS)}"
                )
            elif value is not None and not ACTION_LIMITS[key][0] <= float(value) <= ACTION_LIMITS[key][1]:
                low, high = ACTION_LIMITS[key]
                problems.append(f"{path}.actions.{target}.{key} must be between {low:g} and {high:g}.")
        if action.get("ec50") is not None and action.get("ec50_nm") is not None:
            problems.append(f"{path}.actions.{target} gives both ec50 and ec50_nm. Use one of them.")
        if action.get("ec50_nm") is not None and not mw:
            problems.append(
                f"{path}.actions.{target} gives a potency in nanomolar, so {path} needs mw_g_per_mol, "
                "the molecular weight, to convert it."
            )
    return problems


def resolve_actions(spec: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Turns what was written down into the three numbers the equations use, per target."""
    mw = spec.get("mw_g_per_mol")
    out: dict[str, dict[str, float]] = {}
    for target, action in (spec.get("actions") or {}).items():
        resolved = {key: float(value) for key, value in action.items() if key in ACTION_FIELDS and value is not None}
        if action.get("ec50_nm") is not None:
            resolved["ec50"] = float(action["ec50_nm"]) * float(mw) * NANOMOLAR_TO_MG_PER_L
        out[target] = resolved
    return out


def evidence_gaps(raw: dict[str, Any]) -> tuple[list[tuple[str, str]], int]:
    """Lists constants with no cited source, and how many constants there are in total."""
    gaps: list[tuple[str, str]] = []
    total = 0

    def visit(path: str, source: Any, note: str) -> None:
        nonlocal total
        total += 1
        if any(word in str(source).lower() for word in UNCITED):
            gaps.append((path, note))

    for name, entry in raw["patient"].items():
        if "prior" in entry:
            visit(f"patient.{name}", entry["source"], f"{entry['note']}: how missing values are sampled")
    for name, entry in raw["system"].items():
        visit(f"system.{name}", entry["source"], entry["note"])
    for name, pathogen in raw["pathogens"].items():
        for field, entry in pathogen.items():
            if field != "label":
                visit(f"pathogens.{name}.{field}", entry["source"], entry["note"])
    for name, drug in raw["drugs"].items():
        for topic, source in drug["sources"].items():
            visit(f"drugs.{name}.{topic}", source, str(source) if str(source) != "assumption" else f"{topic} of {name}")
    for name, drug in raw["drugs"].items():
        if "actions" in drug and not drug.get("mw_g_per_mol"):
            gaps.append((f"drugs.{name}.mw_g_per_mol", f"molecular weight of {name}, needed to judge whether it could be made"))
            total += 1
    for name, entry in raw.get("targets", {}).items():
        visit(f"targets.{name}", entry["source"], entry["note"])
    for name, entry in raw.get("conditions", {}).items():
        visit(f"conditions.{name}", entry["source"], entry["note"])
    return gaps, total


@dataclass(frozen=True)
class Knowledge:
    raw: dict[str, Any]
    patient: dict[str, dict[str, Any]]
    sys_names: tuple[str, ...]
    sys_values: np.ndarray
    sys_iiv: np.ndarray
    path_names: tuple[str, ...]
    path_fields: tuple[str, ...]
    path_values: np.ndarray
    path_iiv: np.ndarray
    drug_names: tuple[str, ...]
    drug_table: np.ndarray
    drug_iiv: np.ndarray
    targets: dict[str, dict[str, Any]]
    conditions: dict[str, dict[str, Any]]

    @property
    def n_pathogens(self) -> int:
        return len(self.path_names)

    def drug_slot(self, name: str) -> int:
        return self.drug_names.index(name)

    def drug_meta(self, name: str) -> dict[str, Any]:
        return self.raw["drugs"][name]


RAW: dict[str, Any] = yaml.safe_load(_read_resource("physiology.yaml"))

TARGETS: tuple[str, ...] = tuple(RAW.get("targets", {}))
"""The molecular targets a compound can act on. Adding one to physiology.yaml adds it everywhere."""

DRUG_FIELDS: tuple[str, ...] = BASE_DRUG_FIELDS + tuple(f"{t}:{a}" for t in TARGETS for a in ACTION_FIELDS)
"""Every number that describes a compound: how the body handles it, then what it does to each target."""

DRUG_DEFAULTS.update({f"{t}:{a}": ACTION_DEFAULTS[a] for t in TARGETS for a in ACTION_FIELDS})

TARGET_RECOVERY_RATE_PER_H: np.ndarray = np.array(
    [1.0 / float(RAW["targets"][t]["recovery_h"]) for t in TARGETS], dtype=np.float32
)
"""How fast the body remakes each target after an irreversible inhibitor destroyed it."""


def build_drug_row(spec: dict[str, Any]) -> np.ndarray:
    """Turns a mechanistic drug description into one row of the drug table."""
    row = dict(DRUG_DEFAULTS)
    for key in BASE_DRUG_FIELDS:
        if key in spec and spec[key] is not None:
            row[key] = float(spec[key])
    for target, action in resolve_actions(spec).items():
        for key, value in action.items():
            row[f"{target}:{key}"] = value
    return np.array([row[k] for k in DRUG_FIELDS], dtype=np.float32)


MAX_DRUGS = len(RAW["drugs"]) + SPARE_DRUG_SLOTS
"""Number of drug slots. Named drugs fill the first slots, and sessions may define
hypothetical drugs in the rest. It grows by itself as drugs are added."""


def load_knowledge(raw: dict[str, Any] = RAW) -> Knowledge:
    problems = validate_knowledge(raw)
    if problems:
        raise KnowledgeError("physiology.yaml has problems:\n- " + "\n- ".join(problems))
    sys_names = tuple(raw["system"].keys())
    sys_values = np.array([raw["system"][k]["value"] for k in sys_names], dtype=np.float32)
    sys_iiv = np.array([raw["system"][k]["iiv"] for k in sys_names], dtype=np.float32)

    path_names = tuple(raw["pathogens"].keys())
    first = raw["pathogens"][path_names[0]]
    path_fields = tuple(k for k in first if k != "label")
    path_values = np.array(
        [[raw["pathogens"][p][f]["value"] for f in path_fields] for p in path_names], dtype=np.float32
    )
    path_iiv = np.array(
        [[raw["pathogens"][p][f]["iiv"] for f in path_fields] for p in path_names], dtype=np.float32
    )

    drug_names = tuple(raw["drugs"].keys())
    table = np.tile(build_drug_row({}), (MAX_DRUGS, 1))
    for i, name in enumerate(drug_names):
        table[i] = build_drug_row(raw["drugs"][name])
    iiv = np.array([DRUG_IIV.get(k, 0.0) for k in DRUG_FIELDS], dtype=np.float32)

    return Knowledge(
        raw=raw,
        patient=raw["patient"],
        sys_names=sys_names,
        sys_values=sys_values,
        sys_iiv=sys_iiv,
        path_names=path_names,
        path_fields=path_fields,
        path_values=path_values,
        path_iiv=path_iiv,
        drug_names=drug_names,
        drug_table=table,
        drug_iiv=iiv,
        targets=raw.get("targets", {}),
        conditions=raw.get("conditions", {}),
    )


KNOWLEDGE = load_knowledge()


def load_json_resource(name: str) -> dict[str, Any]:
    return json.loads(_read_resource(name))
