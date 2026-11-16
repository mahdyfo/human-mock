"""What a molecule is, rather than what it does to the body.

Two things live here, and neither touches the equations.

The library is a shelf of real compounds, described in the same terms the body
understands. A search can try what already exists before inventing anything.

Feasibility says where real small molecules live. A search is free to describe a
compound of pure wishful thinking, so every invented compound is checked against these
limits and the answer travels with the result. Nothing is ever refused for being
implausible, because the simulation is still a valid question about the model. It is
reported, so a high score from an impossible molecule cannot be read as a finding.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any

import yaml

from humanmock.knowledge import (
    ACTION_INPUT_FIELDS,
    BASE_DRUG_FIELDS,
    KNOWLEDGE,
    NANOMOLAR_TO_MG_PER_L,
    TARGETS,
    _read_resource,
    action_problems,
)

STATUSES = ("approved", "investigational", "tool_compound")
LIBRARY_DETAILS = ("label", "status", "about", "routes", "typical_dose_mg", "typical_every_hours", "sources")
COMPOUND_FIELDS = BASE_DRUG_FIELDS + ("mw_g_per_mol", "logp", "actions")
ROUTES = ("oral", "iv", "topical")


class LibraryError(ValueError):
    """Raised when library.yaml is incomplete or misspelled."""


def _problems(raw: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for name, entry in raw["compounds"].items():
        if name in KNOWLEDGE.drug_names:
            problems.append(f"compounds.{name} has the same name as a drug in physiology.yaml.")
        for key in ("label", "status", "about", "routes", "typical_dose_mg", "typical_every_hours", "sources"):
            if key not in entry:
                problems.append(f"compounds.{name} needs {key}.")
        if entry.get("status") not in STATUSES:
            problems.append(f"compounds.{name}.status must be one of {', '.join(STATUSES)}.")
        for route in entry.get("routes", []):
            if route not in ROUTES:
                problems.append(f"compounds.{name} lists unknown route {route}. Use any of {', '.join(ROUTES)}.")
        if not entry.get("routes"):
            problems.append(f"compounds.{name} needs at least one route.")
        if not entry.get("mw_g_per_mol"):
            problems.append(f"compounds.{name} needs mw_g_per_mol, its molecular weight.")
        if entry.get("logp") is None:
            problems.append(f"compounds.{name} needs logp.")
        known = COMPOUND_FIELDS + LIBRARY_DETAILS
        for key in entry:
            if key not in known:
                close = difflib.get_close_matches(key, known, n=1)
                hint = f" Did you mean {close[0]}?" if close else ""
                problems.append(f"compounds.{name}.{key} is not a compound field.{hint}")
        problems.extend(action_problems(f"compounds.{name}", entry.get("actions"), TARGETS, entry.get("mw_g_per_mol")))
        if not entry.get("actions"):
            problems.append(f"compounds.{name} needs at least one action, or it does nothing.")
    return problems


def _load_library() -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(_read_resource("library.yaml"))
    problems = _problems(raw)
    if problems:
        raise LibraryError("library.yaml has problems:\n- " + "\n- ".join(problems))
    return raw["compounds"]


LIBRARY: dict[str, dict[str, Any]] = _load_library()
FEASIBILITY: dict[str, Any] = yaml.safe_load(_read_resource("feasibility.yaml"))


def compound_spec(name: str) -> dict[str, Any]:
    """A library compound in the shape a session or an arm takes."""
    if name not in LIBRARY:
        close = difflib.get_close_matches(name, tuple(LIBRARY), n=1)
        hint = f" Did you mean {close[0]}?" if close else ""
        raise KeyError(f"No compound named '{name}' in the library.{hint}")
    entry = LIBRARY[name]
    spec: dict[str, Any] = {"name": name}
    for key in COMPOUND_FIELDS:
        if key in entry and entry[key] is not None:
            spec[key] = entry[key]
    return spec


def library_listing() -> list[dict[str, Any]]:
    """Every compound that can be tried, from the library and from the body itself."""
    out = []
    for name in KNOWLEDGE.drug_names:
        meta = KNOWLEDGE.drug_meta(name)
        out.append(
            {
                "name": name,
                "label": meta["label"],
                "status": "approved",
                "about": meta.get("about", ""),
                "where": "body",
                "mw_g_per_mol": meta.get("mw_g_per_mol"),
                "logp": meta.get("logp"),
                "routes": meta.get("routes", ["oral"]),
                "typical_dose_mg": meta.get("typical_dose_mg"),
                "typical_every_hours": meta.get("typical_every_hours"),
                "targets": sorted(meta.get("actions", {})),
            }
        )
    for name, entry in LIBRARY.items():
        out.append(
            {
                "name": name,
                "label": entry["label"],
                "status": entry["status"],
                "about": entry["about"],
                "where": "library",
                "mw_g_per_mol": entry["mw_g_per_mol"],
                "logp": entry["logp"],
                "routes": entry["routes"],
                "typical_dose_mg": entry["typical_dose_mg"],
                "typical_every_hours": entry["typical_every_hours"],
                "targets": sorted(entry.get("actions", {})),
            }
        )
    return out


def library_gaps() -> tuple[list[tuple[str, str]], int]:
    """Lists everything in the library with no cited source, and how many values there are.

    Most of this file was written from memory of the literature, so checking an entry
    against a paper is the most useful thing anyone can do to it.
    """
    from humanmock.knowledge import UNCITED

    gaps: list[tuple[str, str]] = []
    total = 0
    for name, entry in LIBRARY.items():
        for topic, source in entry["sources"].items():
            total += 1
            if any(word in str(source).lower() for word in UNCITED):
                gaps.append((f"compounds.{name}.{topic}", f"{topic} of {entry['label']}"))
    return gaps, total


# ---- Could it be made? ----


@dataclass
class Feasibility:
    """Whether a described compound is something chemistry could produce."""

    makeable: bool = True
    problems: list[str] = field(default_factory=list)
    """Reasons it could not be made. Each one is a plain sentence."""
    notes: list[str] = field(default_factory=list)
    """Things that are possible but would need work, such as a delivery system."""
    unchecked: list[str] = field(default_factory=list)
    """What could not be judged, because the compound did not say what it is."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "makeable": self.makeable,
            "problems": self.problems,
            "notes": self.notes,
            "unchecked": self.unchecked,
            "verdict": self.verdict,
        }

    @property
    def verdict(self) -> str:
        if self.problems:
            return "No small molecule could do this. " + " ".join(self.problems)
        if self.unchecked:
            return "Cannot be judged. " + " ".join(self.unchecked)
        if self.notes:
            return "Could be made, with work. " + " ".join(self.notes)
        return "Within what small molecules can be."


def _within(value: float, limits: dict[str, Any]) -> bool:
    return limits["low"] <= float(value) <= limits["high"]


def check_compound(spec: dict[str, Any]) -> Feasibility:
    """Judges a described compound against what small molecules can actually be."""
    limits = FEASIBILITY["properties"]
    skin, selectivity = FEASIBILITY["skin"], FEASIBILITY["selectivity"]
    out = Feasibility()
    name = spec.get("name", "this compound")
    mw, logp = spec.get("mw_g_per_mol"), spec.get("logp")

    if not mw or logp is None:
        missing = " and ".join(
            part for part, value in (("a molecular weight", mw), ("a logP", logp)) if not value and value != 0
        )
        out.unchecked.append(f"{name} does not give {missing}, so whether it could be made is unknown.")
    else:
        if not _within(mw, limits["mw_g_per_mol"]):
            out.problems.append(
                f"A molecular weight of {float(mw):g} is outside {limits['mw_g_per_mol']['low']:g} to "
                f"{limits['mw_g_per_mol']['high']:g}, where small molecules live."
            )
        if not _within(logp, limits["logp"]):
            out.problems.append(
                f"A logP of {float(logp):g} is outside {limits['logp']['low']:g} to {limits['logp']['high']:g}, "
                "so it would not both dissolve and cross a membrane."
            )

    for key in ("cl_ref_l_h", "v_l_per_kg"):
        if spec.get(key) is not None and not _within(spec[key], limits[key]):
            out.problems.append(
                f"A {key} of {float(spec[key]):g} is outside {limits[key]['low']:g} to {limits[key]['high']:g}. "
                f"{limits[key]['note']}"
            )

    potent = []
    for target, action in (spec.get("actions") or {}).items():
        if action.get("effect") in (None, 0) and not action.get("k_inact"):
            continue
        ec50_nm = action.get("ec50_nm")
        if ec50_nm is None and action.get("ec50") is not None and mw:
            ec50_nm = float(action["ec50"]) / (float(mw) * NANOMOLAR_TO_MG_PER_L)
        if ec50_nm is not None and action.get("effect"):
            if float(ec50_nm) < limits["ec50_nm"]["low"]:
                out.problems.append(
                    f"A potency of {float(ec50_nm):.3g} nM on {target} is below {limits['ec50_nm']['low']:g} nM, "
                    "which nothing has ever reached."
                )
            if float(ec50_nm) <= selectivity["potent_nm"]:
                potent.append(target)
        if action.get("k_inact") and not _within(action["k_inact"], limits["k_inact"]):
            out.problems.append(
                f"A destruction rate of {float(action['k_inact']):g} on {target} is outside "
                f"0 to {limits['k_inact']['high']:g}. {limits['k_inact']['note']}"
            )

    if len(potent) > selectivity["most_targets"]:
        out.problems.append(
            f"Acting on {len(potent)} targets at once, all under {selectivity['potent_nm']:g} nM "
            f"({', '.join(sorted(potent))}), is more than a molecule can be designed to do. {selectivity['note']}"
        )

    absorbed = spec.get("scalp_absorbed")
    if absorbed is not None and float(absorbed) > skin["absorbed_without_help"]:
        if mw and logp is not None:
            crosses = float(mw) <= skin["mw_high"] and skin["logp_low"] <= float(logp) <= skin["logp_high"]
            if not crosses:
                out.notes.append(
                    f"Getting {float(absorbed) * 100:.0f}% of a scalp dose into the skin needs a delivery system, "
                    f"because at {float(mw):g} g/mol and logP {float(logp):g} this molecule does not cross skin "
                    f"well by itself. {skin['note']}"
                )

    out.makeable = not out.problems
    return out


def nearest_compounds(spec: dict[str, Any], most: int = 3) -> list[dict[str, Any]]:
    """The real compounds whose pattern of targets is closest to a described one.

    Distance is measured over the targets, in log potency, so a search result can be
    read as "this is a more potent version of that" rather than as a new molecule.
    """
    wanted = _profile(spec)
    scored = []
    for entry in library_listing():
        known = LIBRARY[entry["name"]] if entry["where"] == "library" else KNOWLEDGE.drug_meta(entry["name"])
        theirs = _profile({**known, "name": entry["name"]})
        if not theirs:
            continue  # A compound that acts on none of these targets resembles nothing here.
        distance = _distance(wanted, theirs)
        if distance is not None:
            scored.append((distance, entry))
    scored.sort(key=lambda pair: pair[0])
    return [
        {"name": entry["name"], "label": entry["label"], "status": entry["status"], "how_close": round(distance, 2)}
        for distance, entry in scored[:most]
    ]


def _profile(spec: dict[str, Any]) -> dict[str, float]:
    """What a compound does, as one number per target: how strongly, and in which direction."""
    import math

    mw = spec.get("mw_g_per_mol")
    out = {}
    for target, action in (spec.get("actions") or {}).items():
        ec50_nm = action.get("ec50_nm")
        if ec50_nm is None and action.get("ec50") is not None and mw:
            ec50_nm = float(action["ec50"]) / (float(mw) * NANOMOLAR_TO_MG_PER_L)
        strength = 0.0
        if action.get("effect") and ec50_nm:
            # Potency on a log scale, so 1 nM and 10 nM are one step apart.
            strength = -math.log10(float(ec50_nm))
            strength = strength if float(action["effect"]) > 0 else -strength
        elif action.get("k_inact"):
            strength = -math.log10(max(1.0 / float(action["k_inact"]), 1e-9))
        if strength:
            out[target] = strength
    return out


def _distance(one: dict[str, float], other: dict[str, float]) -> float | None:
    if not one and not other:
        return None
    total = 0.0
    for target in set(one) | set(other):
        total += (one.get(target, 0.0) - other.get(target, 0.0)) ** 2
    return total**0.5


def course(name: str, days: int, route: str | None = None) -> list[dict[str, Any]]:
    """The usual way a compound is given, as events covering this many days."""
    listing = {entry["name"]: entry for entry in library_listing()}
    if name not in listing:
        raise KeyError(f"No compound named '{name}'.")
    entry = listing[name]
    every = float(entry["typical_every_hours"] or 24.0)
    route = route or (entry["routes"][0] if entry["routes"] else "oral")
    return [
        {
            "type": "dose",
            "drug": name,
            "dose_mg": float(entry["typical_dose_mg"]),
            "route": route,
            "at_hours": 0.0,
            "repeat": max(1, int(days * 24.0 / every)),
            "every_hours": every,
        }
    ]
