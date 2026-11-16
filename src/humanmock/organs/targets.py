"""What drugs have done to the body's molecular targets.

A compound can act on a target in two ways, and they behave very differently.

Reversible binding holds a target down only while the drug is there. It follows the
free drug level from moment to moment, and it stops as soon as the drug is cleared.

Irreversible binding destroys the target. What is left has to be made again, which
takes days. This is why finasteride suppresses DHT all day on one daily dose, even
though the drug itself is gone within hours. A reversible inhibitor would need an
impossible potency to do the same.

So the share of each target still working is a state of the body, and the drug
supplies a rate of destruction rather than an instant effect.
"""

import jax.numpy as jnp

from humanmock.knowledge import TARGET_RECOVERY_RATE_PER_H, TARGETS

from .base import FRACTION, PER_TARGET, Organ, StateDef, hill


def _reversible(free, d, available):
    """Target activity now: what survives, modulated by whatever is reversibly bound."""
    activity = {}
    for i, target in enumerate(TARGETS):
        effect = d[f"{target}:effect"]
        occupancy = hill(free, d[f"{target}:ec50"], d[f"{target}:hill"])
        blocked = jnp.prod(1.0 - jnp.clip(-effect, 0.0, 1.0) * occupancy)
        raised = jnp.sum(jnp.maximum(effect, 0.0) * occupancy)
        activity[target] = jnp.clip(available[i], 0.0, 1.0) * blocked * (1.0 + raised)
    return activity


def _destruction(free, d):
    """How fast each target is being destroyed, per hour."""
    return jnp.stack([jnp.sum(d[f"{target}:k_inact"] * free) for target in TARGETS])


def signals(s, c, e):
    e["target_activity"] = _reversible(e["free_mg_l"], c.drug, s["available"])
    e["scalp_target_activity"] = _reversible(e["scalp_free_mg_l"], c.drug, s["scalp_available"])


def derivative(s, c, e):
    recovery = jnp.asarray(TARGET_RECOVERY_RATE_PER_H)
    return {
        "available": recovery * (1.0 - s["available"]) - _destruction(e["free_mg_l"], c.drug) * s["available"],
        "scalp_available": recovery * (1.0 - s["scalp_available"])
        - _destruction(e["scalp_free_mg_l"], c.drug) * s["scalp_available"],
    }


ORGAN = Organ(
    name="targets",
    description="The share of each molecular target still working, which irreversible inhibitors destroy and the body remakes over days.",
    states=(
        StateDef("available", FRACTION, rate_scale=0.01, per=PER_TARGET, init=1.0, label="Share of each target still working"),
        StateDef("scalp_available", FRACTION, rate_scale=0.01, per=PER_TARGET, init=1.0, label="The same, inside the scalp"),
    ),
    neighbors=("pharmacology",),
    derivative=derivative,
    signals=signals,
)
