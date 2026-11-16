"""Scalp hair follicles: shrinking under androgens, recovery, and permanent loss.

Two things happen at different speeds. Follicles shrink or recover over months,
following the androgen signal in the scalp and how well their growth is supported.
Shrunken follicles are then lost for good over years. That is why treatment gives a
gain in the first year or two and then only slows the decline.

Three targets support growth, and a compound can reach them in any combination:
opening the potassium channel, switching on the prostaglandin F receptor, and blocking
the receptor that prostaglandin D2 holds growth back through.
"""

import jax.numpy as jnp

from .base import FRACTION, Measurement, Organ, StateDef


def _support(amount, largest, half):
    """A saturating contribution to growth. Zero amount gives nothing."""
    amount = jnp.maximum(amount, 0.0)
    return largest * amount / (amount + half)


def growth_support(c, activity):
    """How well follicle growth is supported, where 1 is no help at all."""
    k = c.sys
    return (
        1.0
        + _support(activity["katp_channel"] - 1.0, k["follicle_growth_max"], k["follicle_growth_half"])
        + _support(activity["prostaglandin_f_receptor"] - 1.0, k["fp_growth_max"], k["fp_growth_half"])
        + _support(1.0 - activity["pgd2_receptor_crth2"], k["crth2_growth_max"], k["crth2_growth_half"])
    )


def _settles_at(sensitivity, androgen_signal, growth):
    drive = sensitivity * jnp.maximum(androgen_signal, 0.0)
    return drive / (drive + growth)


def _untreated(c):
    return _settles_at(c.sys["follicle_androgen_sensitivity"], 1.0, 1.0)


def derivative(s, c, e):
    k = c.sys
    goal = _settles_at(
        k["follicle_androgen_sensitivity"],
        e["scalp_androgen_signal"],
        growth_support(c, e["scalp_target_activity"]),
    )
    return {
        "miniaturization": k["k_follicle_remodel"] * (goal - s["miniaturization"]),
        "follicle_loss": k["k_follicle_loss"] * jnp.maximum(s["miniaturization"], 0.0) * (1.0 - s["follicle_loss"]),
    }


def observables(s, c, e):
    alive = 1.0 - jnp.clip(s["follicle_loss"], 0.0, 1.0)
    thick = 1.0 - jnp.clip(s["miniaturization"], 0.0, 1.0)
    return {"hair_density_per_cm2": c.sys["hair_density_max"] * alive * thick}


ORGAN = Organ(
    name="hair",
    description="Scalp follicles that shrink under androgens, recover when the signal falls or growth is supported, and are slowly lost.",
    states=(
        StateDef("miniaturization", FRACTION, rate_scale=0.0002, rest=_untreated, label="Share of follicles that have shrunk"),
        StateDef("follicle_loss", FRACTION, rate_scale=0.00002, label="Share of follicles lost for good"),
    ),
    neighbors=("androgens", "pharmacology"),
    derivative=derivative,
    observables=observables,
    measurements=(
        Measurement("hair_density_per_cm2", "thick hairs per square cm", noise=15.0, neural_range=20.0, label="Scalp hair density", body_part="head", healthy=220.0, severe=60.0),
    ),
)
