"""The body is the ordered list of organ modules below.

To add biology, write a new module that exposes ORGAN and add it to this list.
Signals run in this order, so an organ's signals can read signals from organs
above it. Its derivative and observables can read any signal. Add new organs at
the end unless their signals have to feed an existing organ's signals.
"""

from . import immunity, inflammation, pathogen, pharmacology, systemic, thermoregulation, throat
from . import androgens, circulation, hair, targets
from .base import Organ

ORGANS: tuple[Organ, ...] = (
    pharmacology.ORGAN,
    targets.ORGAN,
    pathogen.ORGAN,
    immunity.ORGAN,
    inflammation.ORGAN,
    throat.ORGAN,
    thermoregulation.ORGAN,
    androgens.ORGAN,
    hair.ORGAN,
    circulation.ORGAN,
    systemic.ORGAN,
)
