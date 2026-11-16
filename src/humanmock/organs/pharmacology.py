"""Drug absorption, distribution, elimination, and the effect each drug exerts.

A drug acts in two ways. Direct effects, such as killing bacteria, are fields of the
drug itself. Everything else goes through molecular targets: the drug changes how
active a target is, and every organ that reads that target responds. That is how one
mechanism gives both a benefit and its side effects.

Only unbound drug engages a target, so the potency of an action is stated against the
free level. That makes it the same kind of number a laboratory measures. This organ
publishes those free levels, and organs/targets.py turns them into target activity.
"""

import jax.numpy as jnp

from humanmock.knowledge import MAX_DRUGS

from .base import AMOUNT, PER_DRUG, Measurement, Organ, StateDef, hill


def signals(s, c, e):
    d = c.drug
    conc = jnp.maximum(s["conc"], 0.0)
    free = conc * d["frac_unbound"]
    kill = d["kill_emax"] * hill(free, d["kill_ec50"], d["kill_hill"])
    e["drug_kill_surface"] = jnp.sum(kill)
    e["drug_kill_reservoir"] = jnp.sum(kill * d["reservoir_penetration"])
    e["antipyretic"] = 1.0 - jnp.prod(1.0 - d["antipyretic_emax"] * hill(conc, d["antipyretic_ec50"]))
    e["analgesic"] = 1.0 - jnp.prod(1.0 - d["analgesic_emax"] * hill(conc, d["analgesic_ec50"]))
    e["gut_insult"] = jnp.sum(d["gut_rate"] * hill(conc, d["gut_ec50"]))
    e["tox_insult"] = jnp.sum(d["tox_rate"] * hill(conc, d["tox_ec50"], 3.0))
    # Only unbound drug reaches a target, so a potency is comparable to a measured one.
    # The targets organ turns these levels into how active each target is.
    e["free_mg_l"] = free
    # Scalp skin sees unbound drug from the blood plus whatever was applied to it directly.
    on_scalp = jnp.maximum(s["scalp"], 0.0) / c.sys["scalp_volume_l"]
    e["scalp_free_mg_l"] = free + on_scalp


def derivative(s, c, e):
    d = c.drug
    p = c.patient
    clearance_scale = (
        d["frac_renal"] * p["crcl"] / 120.0 + (1.0 - d["frac_renal"]) * p["hepatic_function"]
    ) * (p["weight_kg"] / 70.0) ** 0.75
    clearance = d["cl_ref_l_h"] * clearance_scale * (1.0 - c.sys["tox_clearance_loss"] * s["toxicity"])
    volume = d["v_l_per_kg"] * p["weight_kg"]
    from_scalp = d["scalp_ka"] * s["scalp"]
    return {
        "gut": -d["ka"] * s["gut"],
        "scalp": -from_scalp,
        "conc": (d["ka"] * s["gut"] + from_scalp) / volume - clearance / volume * s["conc"],
    }


def observables(s, c, e):
    conc = jnp.maximum(s["conc"], 0.0)
    return {f"conc_slot{i}": conc[i] for i in range(MAX_DRUGS)}


ORGAN = Organ(
    name="pharmacology",
    description="One-compartment drug kinetics per drug slot, by mouth, into a vein, or on the scalp, and what each drug does to its targets.",
    states=(
        StateDef("gut", AMOUNT, rate_scale=0.5, per=PER_DRUG, scale=500.0, label="Drug still in the gut", internal=False),
        StateDef("scalp", AMOUNT, rate_scale=0.1, per=PER_DRUG, scale=5.0, label="Drug in the scalp skin", internal=False),
        StateDef("conc", AMOUNT, rate_scale=0.5, per=PER_DRUG, scale=5.0, label="Drug in the blood", internal=False),
    ),
    neighbors=("systemic", "targets"),
    derivative=derivative,
    signals=signals,
    observables=observables,
    # Responses report drug levels by name, under drug_levels_mg_l.
    measurements=tuple(Measurement(f"conc_slot{i}", "mg per litre", public=False) for i in range(MAX_DRUGS)),
)
