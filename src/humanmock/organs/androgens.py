"""Androgens: DHT made from testosterone, in the blood and in the scalp.

Two enzymes make DHT. Blocking one leaves what the other makes, which is why a drug
that blocks only type 2 cannot lower DHT all the way. Scalp DHT is partly made in the
scalp, so a drug applied there can lower it while leaving the rest of the body alone.
"""

import jax.numpy as jnp

from .base import LEVEL, Measurement, Organ, StateDef


def _production(activity, k):
    type2 = jnp.clip(k["dht_share_type2"], 0.0, 1.0)
    return type2 * activity["five_alpha_reductase_2"] + (1.0 - type2) * activity["five_alpha_reductase_1"]


def _signal(dht, activity, testosterone_share):
    share = jnp.clip(testosterone_share, 0.0, 1.0)
    return (share + (1.0 - share) * jnp.maximum(dht, 0.0)) * activity["androgen_receptor"]


def signals(s, c, e):
    k = c.sys
    e["androgen_signal"] = _signal(s["dht"], e["target_activity"], k["testosterone_signal_share"])
    e["scalp_androgen_signal"] = _signal(s["scalp_dht"], e["scalp_target_activity"], k["scalp_testosterone_signal_share"])


def derivative(s, c, e):
    k = c.sys
    local = jnp.clip(k["scalp_dht_local_share"], 0.0, 1.0)
    made_in_scalp = _production(e["scalp_target_activity"], k)
    return {
        "dht": k["k_dht"] * (_production(e["target_activity"], k) - s["dht"]),
        "scalp_dht": k["k_dht"] * (local * made_in_scalp + (1.0 - local) * s["dht"] - s["scalp_dht"]),
    }


def observables(s, c, e):
    k = c.sys
    female = c.patient["sex_female"]
    usual = k["dht_male_ng_dl"] + (k["dht_female_ng_dl"] - k["dht_male_ng_dl"]) * female
    return {
        "serum_dht_ng_dl": usual * jnp.maximum(s["dht"], 0.0),
        "androgen_signal_pct": 100.0 * e["androgen_signal"],
    }


ORGAN = Organ(
    name="androgens",
    description="DHT in the blood and scalp, relative to this person's usual level, and the androgen signal the body receives.",
    states=(
        StateDef("dht", LEVEL, rate_scale=0.02, init=1.0, center=1.0, label="DHT in the blood, 1 is usual"),
        StateDef("scalp_dht", LEVEL, rate_scale=0.02, init=1.0, center=1.0, label="DHT in the scalp, 1 is usual"),
    ),
    neighbors=("pharmacology",),
    derivative=derivative,
    signals=signals,
    observables=observables,
    measurements=(
        Measurement("serum_dht_ng_dl", "ng per decilitre", noise=8.0, label="DHT in the blood"),
        # A low value stands in for the side effects of losing androgens across the body.
        Measurement("androgen_signal_pct", "percent of usual", noise=10.0, label="Androgen signal in the body", body_part="blood", healthy=100.0, severe=20.0),
    ),
)
