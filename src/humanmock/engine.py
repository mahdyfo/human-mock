"""Runs virtual people forward in time.

A session does not simulate one person. It simulates a cloud of plausible people
who all match the description, because a description never pins down one body.
The spread across that cloud is the uncertainty reported to the caller.

An experiment runs many treatments side by side on copies of the same people, so
the only difference between two results is the treatment.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from humanmock.chemistry import check_compound, compound_spec
from humanmock.knowledge import DRUG_FIELDS, KNOWLEDGE, MAX_DRUGS, SPARE_DRUG_SLOTS, TARGETS, action_problems, build_drug_row
from humanmock.model import (
    COV_INDEX,
    LAYOUT,
    N_LATENT,
    OBS_INDEX,
    OBS_NAMES,
    PUBLIC_OBSERVABLES,
    SERVE_SOLVER,
    SHARES,
    BodyModel,
    SolverConfig,
    advance,
)
from humanmock.organs.base import PER_DRUG, PER_TARGET
from humanmock.population import PatientError, Population

NO_EXPOSURE = -10.0
MAX_SEGMENT_HOURS = 1000.0
"""The solver takes steps of at most an hour and has a step limit, so a long quiet stretch is split up."""
SMALLEST_LEVEL_MG_L = 1e-7
"""Drug levels below this are not reported. Potent drugs act at a few micrograms per litre."""
PHYSIOLOGY_RANGE = 1000.0
"""How many times larger or smaller than its usual value a caller may set a constant."""
ROUTES = ("oral", "iv", "topical")


def _context(model: BodyModel, q: dict):
    return model.context(q["cov"], q["eta_sys"], q["eta_path"], q["eta_drug"], q["table"], q["sys_shift"])


@eqx.filter_jit
def _contexts(model: BodyModel, q: dict):
    return jax.vmap(lambda one: _context(model, one))(q)


@eqx.filter_jit
def _initial_states(model: BodyModel, q: dict):
    return jax.vmap(lambda one: model.initial_state(_context(model, one)))(q)


@eqx.filter_jit
def _segment(model: BodyModel, y, q: dict, oral, iv, scalp, exposure, dt, cfg: SolverConfig):
    """Applies instantaneous events, then advances each virtual person by their own dt."""

    def one(y_i, q_i, oral_i, iv_i, scalp_i, exposure_i, dt_i):
        c = _context(model, q_i)
        y_i = model.apply_events(y_i, c, oral_i, iv_i, exposure_i, scalp_i)
        return advance(model, y_i, c, dt_i, cfg)

    return jax.vmap(one)(y, q, oral, iv, scalp, exposure, dt)


@eqx.filter_jit
def _observe(model: BodyModel, y, q: dict):
    return jax.vmap(lambda y_i, one: model.observe(y_i, _context(model, one)))(y, q)


def _number(value: float) -> float:
    """Five significant figures, so a level of a few micrograms per litre is not rounded to zero."""
    return float(f"{float(value):.5g}")


def spread(column: np.ndarray) -> dict[str, float]:
    low, mid, high = np.percentile(column, [10, 50, 90])
    return {"p10": _number(low), "p50": _number(mid), "p90": _number(high)}


@dataclass
class Particles:
    """The memory of a session. Saving this and restoring it resumes the same bodies."""

    y: np.ndarray
    cov: np.ndarray
    eta_sys: np.ndarray
    eta_path: np.ndarray
    eta_drug: np.ndarray
    member: np.ndarray
    sys_shift: np.ndarray
    """A log multiplier per system constant, from a condition or set by the caller."""

    @property
    def n(self) -> int:
        return self.y.shape[0]

    def params(self, mask: np.ndarray, table: np.ndarray) -> dict:
        """What fixes each person. table holds one drug table for everyone, or one per person."""
        count = int(np.sum(mask)) if mask.dtype == bool else len(mask)
        own = jnp.asarray(table[mask]) if table.ndim == 3 else jnp.broadcast_to(jnp.asarray(table), (count, *table.shape))
        return {
            "cov": jnp.asarray(self.cov[mask]),
            "eta_sys": jnp.asarray(self.eta_sys[mask]),
            "eta_path": jnp.asarray(self.eta_path[mask]),
            "eta_drug": jnp.asarray(self.eta_drug[mask]),
            "sys_shift": jnp.asarray(self.sys_shift[mask]),
            "table": own,
        }

    def to_arrays(self) -> dict[str, np.ndarray]:
        return dict(self.__dict__)

    def with_y(self, y: np.ndarray) -> "Particles":
        return Particles(**{**self.__dict__, "y": y})

    def take(self, rows) -> "Particles":
        return Particles(**{name: value[rows] for name, value in self.__dict__.items()})

    def repeat(self, times: int) -> "Particles":
        """Copies of the same people, one block after another."""
        return Particles(**{name: np.concatenate([value] * times) for name, value in self.__dict__.items()})

    @staticmethod
    def from_arrays(arrays: dict[str, np.ndarray]) -> "Particles":
        names = ("y", "cov", "eta_sys", "eta_path", "eta_drug", "member", "sys_shift")
        return Particles(**{k: arrays[k] for k in names})


@dataclass
class DrugBook:
    """Which drug sits in which slot for a session, including hypothetical drugs."""

    names: list[str]
    table: np.ndarray
    limits: dict[str, dict[str, float]] = field(default_factory=dict)
    feasibility: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Whether each compound loaded into a spare slot is something chemistry could make."""
    from_library: list[str] = field(default_factory=list)

    @staticmethod
    def build(custom: list[dict[str, Any]] | None = None, library: list[str] | None = None) -> "DrugBook":
        names = list(KNOWLEDGE.drug_names)
        table = KNOWLEDGE.drug_table.copy()
        limits = {
            n: {
                "max_single_dose_mg": float(KNOWLEDGE.drug_meta(n).get("max_single_dose_mg", np.inf)),
                "max_daily_dose_mg": float(KNOWLEDGE.drug_meta(n).get("max_daily_dose_mg", np.inf)),
            }
            for n in names
        }
        specs = []
        for wanted in library or []:
            try:
                specs.append(compound_spec(wanted))
            except KeyError as exc:
                raise PatientError(str(exc.args[0])) from None
        specs.extend(custom or [])

        judged: dict[str, dict[str, Any]] = {}
        for spec in specs:
            name = spec["name"]
            if name in names:
                raise PatientError(f"Drug '{name}' already exists.")
            if len(names) >= MAX_DRUGS:
                raise PatientError(
                    f"A session can hold at most {SPARE_DRUG_SLOTS} compounds of its own, counting any loaded "
                    "from the library."
                )
            problems = action_problems(name, spec.get("actions"), TARGETS, spec.get("mw_g_per_mol"))
            if problems:
                raise PatientError(" ".join(problems))
            judged[name] = check_compound(spec).as_dict()
            table[len(names)] = build_drug_row(spec)
            names.append(name)
        return DrugBook(
            names=names,
            table=table,
            limits=limits,
            feasibility=judged,
            from_library=[spec["name"] for spec in specs[: len(library or [])]],
        )

    def slot(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise PatientError(f"Unknown drug '{name}'. Known drugs are {', '.join(self.names)}.") from None


def expand_events(events: list[dict[str, Any]], duration_h: float) -> list[dict[str, Any]]:
    """Turns repeating doses into individual events inside this step."""
    out = []
    for event in events:
        repeat = int(event.get("repeat") or 1)
        every = float(event.get("every_hours") or 0.0)
        if repeat > 1 and every <= 0:
            raise PatientError("An event with repeat above 1 needs every_hours above 0.")
        for k in range(repeat):
            at = float(event.get("at_hours", 0.0)) + k * every
            if at < 0 or at >= duration_h:
                raise PatientError(
                    f"Event at {at} h is outside this step of {duration_h} h. Lengthen duration or move the event."
                )
            item = {key: v for key, v in event.items() if key not in ("repeat", "every_hours")}
            item["at_hours"] = at
            out.append(item)
    return sorted(out, key=lambda e: e["at_hours"])


def condition_names() -> tuple[str, ...]:
    return KNOWLEDGE.path_names + tuple(KNOWLEDGE.conditions)


def _unknown(kind: str, name: str, known: tuple[str, ...]) -> PatientError:
    close = difflib.get_close_matches(name, known, n=1)
    hint = f" Did you mean {close[0]}?" if close else ""
    return PatientError(f"Unknown {kind} '{name}'.{hint} Known {kind}s are {', '.join(known)}.")


def physiology_shift(physiology: dict[str, float] | None) -> dict[int, float]:
    """Turns constants a caller set into log multipliers of their usual values."""
    shift = {}
    for name, value in (physiology or {}).items():
        if name not in KNOWLEDGE.sys_names:
            raise _unknown("physiology constant", name, KNOWLEDGE.sys_names)
        index = KNOWLEDGE.sys_names.index(name)
        usual = float(KNOWLEDGE.sys_values[index])
        if not (math.isfinite(value) and usual / PHYSIOLOGY_RANGE <= value <= usual * PHYSIOLOGY_RANGE):
            raise PatientError(
                f"physiology.{name}={value} is out of range. Its usual value is {usual:g}, and it can be set from "
                f"{usual / PHYSIOLOGY_RANGE:g} to {usual * PHYSIOLOGY_RANGE:g}."
            )
        shift[index] = math.log(value / usual)
    return shift


class _Plan:
    """Who receives what, and when. Each row is one virtual person."""

    def __init__(self, n: int):
        self.n = n
        self.cuts: dict[float, dict[str, np.ndarray]] = {}
        self.nothing = self._blank()

    def _blank(self) -> dict[str, np.ndarray]:
        doses = {route: np.zeros((self.n, MAX_DRUGS), dtype=np.float32) for route in ROUTES}
        return {**doses, "exposure": np.full((self.n, KNOWLEDGE.n_pathogens), NO_EXPOSURE, dtype=np.float32)}

    def add(self, rows, event: dict[str, Any], book: DrugBook) -> None:
        cut = self.cuts.setdefault(float(event["at_hours"]), self._blank())
        if event["type"] == "dose":
            route = event.get("route", "oral")
            if route not in ROUTES:
                raise PatientError(f"Unknown route '{route}'. Use one of {', '.join(ROUTES)}.")
            cut[route][rows, book.slot(event["drug"])] += float(event["dose_mg"])
        elif event["type"] == "exposure":
            if event["pathogen"] not in KNOWLEDGE.path_names:
                raise _unknown("pathogen", event["pathogen"], KNOWLEDGE.path_names)
            slot = KNOWLEDGE.path_names.index(event["pathogen"])
            usual = float(KNOWLEDGE.path_values[slot, KNOWLEDGE.path_fields.index("log10_inoculum")])
            cut["exposure"][rows, slot] = float(event.get("log10_inoculum", usual))
        else:
            raise PatientError(f"Unknown event type '{event['type']}'.")


class Simulator:
    def __init__(
        self,
        members: list[BodyModel] | None = None,
        meta: dict[str, Any] | None = None,
        population: Population | None = None,
        solver: SolverConfig = SERVE_SOLVER,
    ):
        self.members = members or [BodyModel.create(jax.random.PRNGKey(0))]
        self.meta = meta or {"status": "prior_only", "model_id": "prior-v1"}
        self.population = population or Population()
        self.solver = solver

    @property
    def model_id(self) -> str:
        return str(self.meta.get("model_id", "prior-v1"))

    # ---- Creating people ----

    def create_particles(
        self,
        patient: dict[str, Any],
        conditions: list[dict[str, Any]],
        book: DrugBook,
        n: int,
        seed: int,
        physiology: dict[str, float] | None = None,
    ) -> tuple[Particles, dict[str, Any]]:
        for cond in conditions:
            if cond["name"] not in condition_names():
                raise _unknown("condition", cond["name"], condition_names())
        infections = [c for c in conditions if c["name"] in KNOWLEDGE.path_names]
        lasting = [c for c in conditions if c["name"] in KNOWLEDGE.conditions]

        rng = np.random.default_rng(seed)
        cov, imputed = self.population.sample(patient, n, rng)
        p = Particles(
            y=np.zeros((n, LAYOUT.size), dtype=np.float32),
            cov=cov.astype(np.float32),
            eta_sys=rng.standard_normal((n, len(KNOWLEDGE.sys_names))).astype(np.float32),
            eta_path=rng.standard_normal((n, KNOWLEDGE.n_pathogens, len(KNOWLEDGE.path_fields))).astype(np.float32),
            eta_drug=rng.standard_normal((n, MAX_DRUGS, len(DRUG_FIELDS))).astype(np.float32),
            member=np.arange(n) % len(self.members),
            sys_shift=np.zeros((n, len(KNOWLEDGE.sys_names)), dtype=np.float32),
        )
        # A lasting condition changes constants first, so each state starts where that person settles.
        starts: dict[str, float] = {}
        for cond in lasting:
            entry = KNOWLEDGE.conditions[cond["name"]]
            severity = float(cond.get("severity", 0.5))
            for name, ends in (entry.get("constants") or {}).items():
                log_multiplier = (1.0 - severity) * math.log(ends["mild"]) + severity * math.log(ends["severe"])
                p.sys_shift[:, KNOWLEDGE.sys_names.index(name)] += log_multiplier
            for name, ends in (entry.get("states") or {}).items():
                starts[name] = (1.0 - severity) * ends["mild"] + severity * ends["severe"]
        for index, log_multiplier in physiology_shift(physiology).items():
            p.sys_shift[:, index] = log_multiplier

        for m, model in enumerate(self.members):
            mask = p.member == m
            p.y[mask] = np.asarray(_initial_states(model, p.params(mask, book.table)))
        for name, value in starts.items():
            p.y[:, LAYOUT.by_name[name][1]] = value
        self._burn_in(p, infections, book.table)
        return p, imputed

    def _burn_in(self, p: Particles, infections: list[dict[str, Any]], table: np.ndarray) -> None:
        """Simulates from exposure up to now, so an illness starts already under way."""
        if not infections:
            return
        for m, model in enumerate(self.members):
            mask = p.member == m
            params = p.params(mask, table)
            ctx = _contexts(model, params)
            plans = []
            for cond in infections:
                slot = KNOWLEDGE.path_names.index(cond["name"])
                onset_h = float(cond.get("days_since_symptom_onset", 1.0)) * 24.0
                before = np.asarray(ctx.path["incubation_h"][:, slot]) + onset_h
                inoculum = np.asarray(ctx.path["log10_inoculum"][:, slot])
                plans.append((slot, before, inoculum))
            plans.sort(key=lambda plan: -plan[1].mean())
            y = jnp.asarray(p.y[mask])
            count = int(mask.sum())
            zero = jnp.zeros((count, MAX_DRUGS))
            for idx, (slot, before, inoculum) in enumerate(plans):
                following = plans[idx + 1][1] if idx + 1 < len(plans) else np.zeros_like(before)
                dt = np.maximum(before - following, 0.0).astype(np.float32)
                exposure = np.full((count, KNOWLEDGE.n_pathogens), NO_EXPOSURE, dtype=np.float32)
                exposure[:, slot] = inoculum
                y = _segment(model, y, params, zero, zero, zero, jnp.asarray(exposure), jnp.asarray(dt), self.solver)
            p.y[mask] = np.asarray(y)

    # ---- Moving through time ----

    def _run(
        self, p: Particles, table: np.ndarray, plan: _Plan, duration_h: float, sample_at: tuple[float, ...] = ()
    ) -> tuple[Particles, list[tuple[float, np.ndarray]]]:
        """Advances every virtual person, stopping at each event and each sampling time."""
        stops = sorted(set(plan.cuts) | {0.0, float(duration_h)} | {t for t in sample_at if 0.0 < t < duration_h})
        cuts = [stops[0]]
        for stop in stops[1:]:
            pieces = math.ceil((stop - cuts[-1]) / MAX_SEGMENT_HOURS)
            start = cuts[-1]
            cuts.extend(start + (stop - start) * (k + 1) / pieces for k in range(pieces - 1))
            cuts.append(stop)
        wanted = set(sample_at)
        samples: list[tuple[float, np.ndarray]] = []
        y = p.y.copy()
        for start, end in zip(cuts[:-1], cuts[1:]):
            cut = plan.cuts.get(start, plan.nothing)
            for m, model in enumerate(self.members):
                mask = p.member == m
                count = int(mask.sum())
                if count == 0:
                    continue
                y[mask] = np.asarray(
                    _segment(
                        model,
                        jnp.asarray(y[mask]),
                        p.params(mask, table),
                        jnp.asarray(cut["oral"][mask]),
                        jnp.asarray(cut["iv"][mask]),
                        jnp.asarray(cut["topical"][mask]),
                        jnp.asarray(cut["exposure"][mask]),
                        jnp.full(count, float(end - start), dtype=jnp.float32),
                        self.solver,
                    )
                )
            if end in wanted:
                samples.append((end, y.copy()))
        return p.with_y(y), samples

    def advance(
        self, p: Particles, book: DrugBook, duration_h: float, events: list[dict[str, Any]]
    ) -> Particles:
        """Advances every virtual person, stopping at each event. Returns new particles."""
        plan = _Plan(p.n)
        for event in expand_events(events, duration_h):
            plan.add(slice(None), event, book)
        return self._run(p, book.table, plan, duration_h)[0]

    # ---- Reading results ----

    def observe(self, p: Particles, book: DrugBook | np.ndarray) -> np.ndarray:
        table = book.table if isinstance(book, DrugBook) else book
        out = np.zeros((p.n, len(OBS_NAMES)), dtype=np.float32)
        for m, model in enumerate(self.members):
            mask = p.member == m
            if mask.any():
                out[mask] = np.asarray(_observe(model, jnp.asarray(p.y[mask]), p.params(mask, table)))
        return out

    def report(
        self, p: Particles, book: DrugBook, include_internal: bool = False, obs: np.ndarray | None = None
    ) -> dict[str, Any]:
        obs = self.observe(p, book) if obs is None else obs
        healthy = np.all(np.isfinite(obs), axis=1) & np.all(np.isfinite(p.y), axis=1)
        result: dict[str, Any] = {"virtual_people": int(p.n), "failed_virtual_people": int((~healthy).sum())}
        if not healthy.any():
            raise RuntimeError("Every virtual person failed to integrate.")
        good = obs[healthy]

        result["observations"] = {name: spread(good[:, OBS_INDEX[name]]) for name in PUBLIC_OBSERVABLES}
        levels = {}
        for slot, name in enumerate(book.names):
            column = good[:, OBS_INDEX[f"conc_slot{slot}"]]
            if float(np.percentile(column, 90)) > SMALLEST_LEVEL_MG_L:
                levels[name] = spread(column)
        result["drug_levels_mg_l"] = levels
        result["share_of_people"] = {
            share.name.replace("_fraction", ""): round(float((good[:, OBS_INDEX[share.measurement]] > share.threshold).mean()), 3)
            for share in SHARES
        }
        if include_internal:
            internal: dict[str, Any] = {}
            y = p.y[healthy]
            for name, off, _, st, _ in LAYOUT.entries:
                if st.per is None:
                    internal[name] = spread(y[:, off])
                else:
                    labels = {PER_DRUG: book.names, PER_TARGET: TARGETS}.get(st.per, KNOWLEDGE.path_names)
                    internal[name] = {label: spread(y[:, off + j]) for j, label in enumerate(labels)}
            latents = y[:, LAYOUT.physio_size :]
            internal["memory_neuron_activity"] = spread(np.abs(latents).max(axis=1))
            internal["memory_neurons_per_organ"] = N_LATENT
            result["internal"] = internal
        return result

    # ---- Many treatments side by side ----

    def experiment(
        self,
        patient: dict[str, Any],
        conditions: list[dict[str, Any]],
        arms: list[dict[str, Any]],
        duration_h: float,
        people: int,
        seed: int,
        physiology: dict[str, float] | None = None,
        sample_at: tuple[float, ...] = (),
        weights: dict[str, float] | None = None,
        average: bool = False,
        stay_close: dict[str, float] | None = None,
        control: int | None = None,
    ) -> dict[str, Any]:
        """Runs every arm on copies of the same people and scores each one.

        Each arm has a name, its own hypothetical compounds, and its own events. An
        arm's score is the weighted sum of its average measurements, at the end or
        averaged over the sampling times. stay_close then takes away a weight times how
        far each person moved from the same person in the control arm, in either
        direction, which is how a side effect is priced.
        """
        weights, stay_close = weights or {}, stay_close or {}
        for name in (*weights, *stay_close):
            if name not in PUBLIC_OBSERVABLES:
                raise _unknown("measurement", name, tuple(PUBLIC_OBSERVABLES))
        if stay_close and control is None:
            raise PatientError("stay_close compares each arm with the control arm, so it needs control to be on.")
        books = [DrugBook.build(arm.get("compounds"), arm.get("library")) for arm in arms]
        base, imputed = self.create_particles(patient, conditions, books[0], people, seed, physiology)
        everyone = base.repeat(len(arms))
        table = np.concatenate([np.broadcast_to(book.table, (people, *book.table.shape)) for book in books])
        plan = _Plan(everyone.n)
        for a, (arm, book) in enumerate(zip(arms, books)):
            for event in expand_events(arm.get("events") or [], duration_h):
                plan.add(slice(a * people, (a + 1) * people), event, book)

        times = tuple(sorted({float(t) for t in sample_at if 0.0 < t < duration_h} | {float(duration_h)}))
        final, samples = self._run(everyone, table, plan, duration_h, times)
        observed = [self.observe(final.with_y(y), table) for _, y in samples]

        names = list(PUBLIC_OBSERVABLES)
        columns = [OBS_INDEX[name] for name in names]
        results = []
        for a, (arm, book) in enumerate(zip(arms, books)):
            rows = slice(a * people, (a + 1) * people)
            last = observed[-1][rows]
            good = np.all(np.isfinite(last), axis=1) & np.all(np.isfinite(final.y[rows]), axis=1)
            entry: dict[str, Any] = {"name": arm["name"], "failed_virtual_people": int((~good).sum())}
            if book.feasibility:
                entry["compounds"] = book.feasibility
            if not good.any():
                # A treatment that breaks the equations gets no score, so a search cannot be rewarded for it.
                results.append({**entry, "score": None, "final": None, "trajectory": None})
                continue
            means = np.stack([obs[rows][good][:, columns].mean(axis=0) for obs in observed])
            entry["final"] = self.report(final.take(rows), book, obs=last)
            entry["final"]["mean"] = {name: _number(means[-1, j]) for j, name in enumerate(names)}
            entry["trajectory"] = {name: [_number(v) for v in means[:, j]] for j, name in enumerate(names)}
            if weights or stay_close:
                used = means.mean(axis=0) if average else means[-1]
                score = sum(w * used[names.index(name)] for name, w in weights.items())
                if stay_close:
                    # The same person in both arms, so the distance is what the treatment did to them.
                    same = slice(control * people, (control + 1) * people)
                    moved = np.stack([np.nanmean(np.abs(obs[rows][good] - obs[same][good])[:, columns], axis=0) for obs in observed])
                    moved = moved.mean(axis=0) if average else moved[-1]
                    score -= sum(w * moved[names.index(name)] for name, w in stay_close.items())
                entry["score"] = _number(score)
            results.append(entry)
        return {"times_hours": list(times), "arms": results, "imputed_parameters": imputed}


def patient_summary(p: Particles) -> dict[str, float]:
    return {name: round(float(p.cov[:, i].mean()), 3) for name, i in COV_INDEX.items()}
