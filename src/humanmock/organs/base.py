"""The contract every organ module follows.

An organ declares its state variables, the organs it talks to, the equations it
knows, and what can be measured. The body assembles organs into one differential
equation and gives each organ its own neural cell and memory neurons. Everything
else, including the API, the data format, and training, reads this declaration,
so a contributor adds biology without touching any other code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp

from humanmock.knowledge import KNOWLEDGE, MAX_DRUGS, TARGETS

# How a state may be corrected by neural networks, so learning cannot break physics.
AMOUNT = "amount"  # Non-negative and cannot appear from nothing, such as a drug level.
COUNT = "count"  # log10 population that cannot appear from nothing, such as bacteria.
FRACTION = "fraction"  # Stays between 0 and 1.
LEVEL = "level"  # Non-negative with a baseline, such as CRP.
FREE = "free"  # Real-valued, such as temperature.
KINDS = (AMOUNT, COUNT, FRACTION, LEVEL, FREE)

PER_DRUG = "drug"
PER_PATHOGEN = "pathogen"
PER_TARGET = "target"


def _readable(name: str) -> str:
    return name.replace("_", " ").capitalize()


@dataclass(frozen=True)
class StateDef:
    """One thing the body keeps track of over time."""

    name: str
    kind: str
    rate_scale: float
    """Largest correction per hour a neural cell may apply to this state."""
    per: str | None = None
    """PER_DRUG, PER_PATHOGEN, or PER_TARGET holds one value for each. None holds a single value."""
    init: float = 0.0
    init_from: str | None = None
    """A patient parameter that sets the starting value instead of init."""
    rest: Callable | None = None
    """rest(c) returns the value this state settles at in this person, and it starts there instead of at init."""
    center: float = 0.0
    scale: float = 1.0
    label: str = ""
    """What the web UI calls this state. Leave it out to use the name."""
    internal: bool = True
    """Whether the web UI lists it as something inside the body. Turn this off for a state a measurement already shows."""

    @property
    def size(self) -> int:
        return {None: 1, PER_DRUG: MAX_DRUGS, PER_PATHOGEN: KNOWLEDGE.n_pathogens, PER_TARGET: len(TARGETS)}[self.per]

    @property
    def title(self) -> str:
        return self.label or _readable(self.name)


@dataclass(frozen=True)
class Measurement:
    """Something that can be measured. It becomes usable in data files and API responses."""

    name: str
    unit: str
    noise: float = 1.0
    """Starting measurement noise, in the same unit. Training adjusts it."""
    neural_range: float = 0.0
    """Largest correction the observation network may apply. Zero reads the equations directly."""
    public: bool = True
    """Whether API responses list it under observations."""
    label: str = ""
    """What the web UI calls this measurement. Leave it out to use the name."""
    body_part: str = ""
    """Where the body diagram shows it: head, throat, lungs, heart, liver, gut, kidneys, skin, or blood."""
    healthy: float = 0.0
    """The value that shows no colour on the body diagram."""
    severe: float = 10.0
    """The value that shows full colour on the body diagram."""
    germs: bool = False
    """Whether the body diagram draws it as germs rather than as colour."""

    @property
    def title(self) -> str:
        return self.label or _readable(self.name)


@dataclass(frozen=True)
class Share:
    """The share of people past a threshold, for trial outcomes such as "40% had a fever"."""

    name: str
    measurement: str
    threshold: float
    softness: float
    """How gradually the threshold applies during training. Responses use a hard cut-off."""
    noise: float = 0.1
    label: str = ""
    """What the web UI calls this share. Leave it out to use the name."""

    @property
    def key(self) -> str:
        """The name used under share_of_people in API responses."""
        return self.name.replace("_fraction", "")

    @property
    def title(self) -> str:
        return self.label or _readable(self.key)


@dataclass(frozen=True)
class Organ:
    name: str
    states: tuple[StateDef, ...]
    neighbors: tuple[str, ...]
    """The organs whose states this organ's neural cell may see. Keep these to real physiological links."""
    derivative: Callable
    """derivative(s, c, e) returns the rate of change of every state this organ owns."""
    signals: Callable | None = None
    """signals(s, c, e) publishes values into e, for organs listed below this one."""
    observables: Callable | None = None
    """observables(s, c, e) returns a value for every name in measurements."""
    measurements: tuple[Measurement, ...] = ()
    shares: tuple[Share, ...] = ()
    description: str = ""


def sigmoid(x):
    return 1.0 / (1.0 + jnp.exp(-jnp.clip(x, -30.0, 30.0)))


def hill(conc, ec50, h=1.0):
    """Saturating dose-response. Safe at zero concentration."""
    c = jnp.maximum(conc, 0.0) + 1e-9
    return c**h / (ec50**h + c**h)
