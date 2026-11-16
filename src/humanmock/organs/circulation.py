"""Blood vessels and salt handling: the side effects that limit a dose.

Two targets act here. Opening a potassium channel relaxes blood vessels, which is the
limit on a channel opener taken by mouth, and the same channel supports hair growth in
the follicle. Blocking the mineralocorticoid receptor also lowers pressure and holds
potassium back, which is the limit on spironolactone, and driving it harder moves both
the other way.
"""

import jax.numpy as jnp

from .base import FREE, LEVEL, Measurement, Organ, Share, StateDef


def _mr_shift(e):
    """How far the mineralocorticoid receptor is from its usual activity.

    Positive means blocked, which lowers pressure and holds potassium back. Negative
    means driven harder, which does the opposite. Both directions are here, so a search
    cannot treat one of them as free.
    """
    return jnp.clip(1.0 - e["target_activity"]["mineralocorticoid_receptor"], -1.0, 1.0)


def derivative(s, c, e):
    k = c.sys
    opening = jnp.maximum(e["target_activity"]["katp_channel"] - 1.0, 0.0)
    goal = k["potassium_rise_per_mr_block"] * _mr_shift(e)
    return {
        "vasodilation": k["k_vasodilation"] * (opening - s["vasodilation"]),
        "potassium_shift": k["k_potassium"] * (goal - s["potassium_shift"]),
    }


def observables(s, c, e):
    k = c.sys
    relaxed = jnp.maximum(s["vasodilation"], 0.0)
    fall = k["bp_drop_max"] * relaxed / (relaxed + k["bp_drop_half"]) + k["bp_drop_per_mr_block"] * _mr_shift(e)
    return {
        "systolic_pressure_mmhg": c.patient["systolic_bp_mmhg"] - fall,
        "potassium_mmol_l": c.patient["potassium_mmol_l"] + s["potassium_shift"],
    }


ORGAN = Organ(
    name="circulation",
    description="Blood vessel relaxation and salt handling, which set the dose a compound acting on these targets can be given at.",
    states=(
        StateDef("vasodilation", LEVEL, rate_scale=0.02, label="Blood vessel relaxation"),
        StateDef("potassium_shift", FREE, rate_scale=0.005, label="Change in blood potassium"),
    ),
    neighbors=("pharmacology",),
    derivative=derivative,
    observables=observables,
    measurements=(
        Measurement("systolic_pressure_mmhg", "mmHg", noise=8.0, neural_range=5.0, label="Blood pressure, upper number", body_part="heart", healthy=100.0, severe=75.0),
        Measurement("potassium_mmol_l", "mmol per litre", noise=0.3, neural_range=0.2, label="Blood potassium", body_part="blood", healthy=4.5, severe=6.0),
    ),
    # Above 5.5 mmol/L is usually called raised, and it is why spironolactone needs blood tests.
    shares=(Share("high_potassium_fraction", "potassium_mmol_l", 5.5, 0.15, noise=0.05, label="Raised potassium"),),
)
