"""Targets, lasting conditions, and the hair loss example. Failing here means a mechanism is wrong."""

import jax.numpy as jnp
import numpy as np
import pytest

from humanmock.engine import DrugBook
from humanmock.knowledge import DRUG_FIELDS, KNOWLEDGE, TARGETS, build_drug_row
from humanmock.model import LAYOUT, OBS_INDEX
from humanmock.organs.targets import _reversible
from humanmock.population import PatientError

MAN = {"age_years": 35, "sex": "male", "weight_kg": 78}
HAIR_LOSS = [{"name": "pattern_hair_loss", "severity": 0.5}]
YEAR = 8760.0
HAIR = "hair_density_per_cm2"
DHT = "serum_dht_ng_dl"
PRESSURE = "systolic_pressure_mmhg"


def median(sim, book, p, name):
    return float(np.nanmedian(sim.observe(p, book)[:, OBS_INDEX[name]]))


def state(p, name):
    return float(np.median(p.y[:, LAYOUT.by_name[name][1]]))


def course(drug, mg, hours=YEAR, every=24.0, route="oral"):
    return [{"type": "dose", "drug": drug, "dose_mg": mg, "route": route, "at_hours": 0.0, "repeat": int(hours / every), "every_hours": every}]


@pytest.fixture(scope="module")
def balding(sim, book):
    return sim.create_particles(MAN, HAIR_LOSS, book, 8, 1)[0]


@pytest.fixture(scope="module")
def untreated(sim, book, balding):
    return sim.advance(balding, book, YEAR, [])


@pytest.fixture(scope="module")
def on_finasteride(sim, book, balding):
    return sim.advance(balding, book, YEAR, course("finasteride", 1.0))


def activity(rows, free, available=None):
    """Target activity at these free drug levels, with every target intact unless said otherwise."""
    table = jnp.asarray(np.stack([build_drug_row(row) for row in rows]))
    intact = jnp.ones(len(TARGETS)) if available is None else jnp.asarray(available)
    return _reversible(jnp.asarray(free), {name: table[:, i] for i, name in enumerate(DRUG_FIELDS)}, intact)


def test_a_target_with_no_drug_acting_on_it_keeps_its_usual_activity():
    result = activity([{}, {}], [5.0, 5.0])
    assert set(result) == set(TARGETS)
    assert all(float(value) == 1.0 for value in result.values())


def test_blockers_of_one_target_combine_without_passing_a_complete_block():
    blocker = {"actions": {"androgen_receptor": {"effect": -0.9, "ec50": 0.01}}}
    one = float(activity([blocker, {}], [10.0, 0.0])["androgen_receptor"])
    two = float(activity([blocker, blocker], [10.0, 10.0])["androgen_receptor"])
    assert 0.09 < one < 0.11
    assert 0.0 < two < one


def test_an_activator_raises_only_its_own_target():
    opener = {"actions": {"katp_channel": {"effect": 2.0, "ec50": 1.0}}}
    result = activity([opener], [1.0])
    assert float(result["katp_channel"]) == pytest.approx(2.0, rel=1e-3)
    assert float(result["androgen_receptor"]) == 1.0


def test_a_target_that_has_been_destroyed_cannot_be_activated():
    opener = {"actions": {"katp_channel": {"effect": 2.0, "ec50": 1.0}}}
    gone = [0.0] * len(TARGETS)
    assert float(activity([opener], [1.0], gone)["katp_channel"]) == 0.0


def test_a_potency_in_nanomolar_matches_the_same_potency_in_mg_per_litre():
    """1 nM of a compound of molecular weight 400 is 0.0004 mg/L."""
    molar = {"mw_g_per_mol": 400.0, "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 1.0}}}
    mass = {"actions": {"androgen_receptor": {"effect": -1.0, "ec50": 0.0004}}}
    one = float(activity([molar], [0.0004])["androgen_receptor"])
    two = float(activity([mass], [0.0004])["androgen_receptor"])
    assert one == pytest.approx(two, rel=1e-4) and one == pytest.approx(0.5, rel=1e-3)


def test_a_potency_in_nanomolar_without_a_molecular_weight_is_refused():
    with pytest.raises(PatientError, match="molecular weight"):
        DrugBook.build([{"name": "x", "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 1.0}}}])


def test_a_healthy_scalp_keeps_its_hair(sim, book):
    p, _ = sim.create_particles(MAN, [], book, 8, 1)
    later = sim.advance(p, book, YEAR, [])
    assert median(sim, book, later, HAIR) == pytest.approx(median(sim, book, p, HAIR), rel=0.01)
    assert median(sim, book, p, HAIR) > 200


def test_a_more_severe_condition_starts_with_less_hair(sim, book):
    mild, _ = sim.create_particles(MAN, [{"name": "pattern_hair_loss", "severity": 0.1}], book, 8, 1)
    severe, _ = sim.create_particles(MAN, [{"name": "pattern_hair_loss", "severity": 0.9}], book, 8, 1)
    assert median(sim, book, severe, HAIR) < 0.6 * median(sim, book, mild, HAIR)


def test_untreated_pattern_hair_loss_slowly_gets_worse(sim, book, balding, untreated):
    # Kaufman 1998 reports the placebo group losing about 2.5% of its hair count in a year. Not re-verified.
    change = median(sim, book, untreated, HAIR) / median(sim, book, balding, HAIR) - 1.0
    assert -0.05 < change < -0.01


def test_finasteride_lowers_dht_and_regrows_hair(sim, book, balding, on_finasteride):
    # The label reports serum DHT about 65 to 70% lower. Kaufman 1998 reports about 10% more hair in a year.
    dht = median(sim, book, on_finasteride, DHT) / median(sim, book, balding, DHT)
    hair = median(sim, book, on_finasteride, HAIR) / median(sim, book, balding, HAIR) - 1.0
    assert 0.28 < dht < 0.38
    assert 0.05 < hair < 0.15


def test_a_lower_finasteride_dose_suppresses_dht_almost_as_much(sim, book, balding, on_finasteride):
    """The label reports 57% at 0.2 mg against 67% at 1 mg, which is why the dose-response is flat."""
    low = sim.advance(balding, book, YEAR, course("finasteride", 0.2))
    start = median(sim, book, balding, DHT)
    assert 0.38 < median(sim, book, low, DHT) / start < 0.48
    assert median(sim, book, low, DHT) > median(sim, book, on_finasteride, DHT)


def test_an_irreversible_inhibitor_keeps_working_after_the_drug_has_gone(sim, book, balding):
    """Finasteride is cleared within hours, yet one daily dose suppresses DHT all day.

    This only works because the enzyme itself has to be remade, which takes days.
    """
    level = "conc_slot" + str(KNOWLEDGE.drug_slot("finasteride"))
    peak = sim.advance(balding, book, 1.0, course("finasteride", 1.0, 1.0))
    dosed = sim.advance(balding, book, 24.0 * 14, course("finasteride", 1.0, 24.0 * 14))
    base = median(sim, book, balding, DHT)
    # A day after the last of fourteen daily doses, almost none of the drug is left.
    assert median(sim, book, dosed, level) < 0.1 * median(sim, book, peak, level)
    assert median(sim, book, dosed, DHT) < 0.45 * base
    # Two more days with no drug at all, and it is still working.
    assert median(sim, book, sim.advance(dosed, book, 48.0, []), DHT) < 0.7 * base
    # The enzyme comes back over days, and DHT follows it.
    assert median(sim, book, sim.advance(dosed, book, 24.0 * 14, []), DHT) > 0.9 * base


def test_destroying_a_target_shows_up_as_less_of_it_being_available(sim, book, balding):
    index = TARGETS.index("five_alpha_reductase_2")
    dosed = sim.advance(balding, book, 24.0 * 14, course("finasteride", 1.0, 24.0 * 14))
    available = float(np.median(dosed.y[:, LAYOUT.by_name["available"][1] + index]))
    assert 0.0 < available < 0.25
    untouched = float(np.median(dosed.y[:, LAYOUT.by_name["available"][1] + TARGETS.index("katp_channel")]))
    assert untouched == pytest.approx(1.0, abs=1e-3)


def test_a_reversible_blocker_stops_working_as_soon_as_it_is_cleared(sim):
    """The opposite case, so the difference between the two mechanisms is visible.

    This compound blocks the same enzyme just as hard, but only while it is present.
    """
    book = DrugBook.build(
        [
            {
                "name": "reversible",
                "mw_g_per_mol": 300.0,
                "cl_ref_l_h": 30.0,
                "actions": {"five_alpha_reductase_2": {"effect": -1.0, "ec50_nm": 100.0}},
            }
        ]
    )
    p, _ = sim.create_particles(MAN, HAIR_LOSS, book, 8, 1)
    doses = [{"type": "dose", "drug": "reversible", "dose_mg": 50.0, "at_hours": 12.0 * k} for k in range(28)]
    taking = sim.advance(p, book, 12.0 * 27 + 4.0, doses)
    base = median(sim, book, p, DHT)
    assert median(sim, book, taking, DHT) < 0.8 * base
    # Two days after the last dose it has no effect left, where finasteride still would.
    assert median(sim, book, sim.advance(taking, book, 48.0, []), DHT) > 0.95 * base


def test_blocking_both_enzymes_lowers_dht_further_than_blocking_one(sim, book, balding, on_finasteride):
    both = sim.advance(balding, book, YEAR / 2, course("dutasteride", 0.5, YEAR / 2))
    assert median(sim, book, both, DHT) < 0.4 * median(sim, book, on_finasteride, DHT)


def test_hair_gained_on_treatment_is_lost_again_after_stopping(sim, book, untreated, on_finasteride):
    stopped = sim.advance(on_finasteride, book, 2 * YEAR, [])
    never = sim.advance(untreated, book, 2 * YEAR, [])
    assert median(sim, book, on_finasteride, HAIR) > 1.08 * median(sim, book, untreated, HAIR)
    assert median(sim, book, stopped, HAIR) < 1.03 * median(sim, book, never, HAIR)
    assert median(sim, book, stopped, DHT) == pytest.approx(median(sim, book, never, DHT), rel=0.02)


def test_one_target_gives_both_the_benefit_and_the_side_effect(sim, book, balding, untreated):
    """Minoxidil by mouth grows hair and lowers blood pressure, because both read the same channel."""
    half = YEAR / 2
    low = sim.advance(balding, book, half, course("minoxidil", 5.0, half))
    high = sim.advance(balding, book, half, course("minoxidil", 40.0, half))
    start = median(sim, book, balding, PRESSURE)
    assert median(sim, book, low, HAIR) > median(sim, book, balding, HAIR)
    assert start - median(sim, book, low, PRESSURE) < 8.0
    assert start - median(sim, book, high, PRESSURE) > 12.0
    assert median(sim, book, high, "heart_rate_bpm") > median(sim, book, balding, "heart_rate_bpm") + 2.0


def test_a_dose_on_the_scalp_acts_there_and_spares_the_body(sim, book, balding):
    half = YEAR / 2
    by_mouth = sim.advance(balding, book, half, course("minoxidil", 40.0, half))
    on_scalp = sim.advance(balding, book, half, course("minoxidil", 50.0, half, every=12.0, route="topical"))
    start = median(sim, book, balding, PRESSURE)
    assert median(sim, book, on_scalp, HAIR) > median(sim, book, balding, HAIR) * 1.04
    assert start - median(sim, book, on_scalp, PRESSURE) < 0.3 * (start - median(sim, book, by_mouth, PRESSURE))


def test_a_hypothetical_compound_acts_only_through_its_targets(sim, balding):
    book = DrugBook.build(
        [
            {"name": "inert", "cl_ref_l_h": 2.0},
            {"name": "scalp_blocker", "cl_ref_l_h": 2.0, "scalp_absorbed": 0.05, "actions": {"androgen_receptor": {"effect": -0.9, "ec50": 0.01}}},
        ]
    )
    half = YEAR / 2
    nothing = sim.advance(balding, book, half, [])
    inert = sim.advance(balding, book, half, course("inert", 50.0, half))
    blocker = sim.advance(balding, book, half, course("scalp_blocker", 2.0, half, route="topical"))
    assert median(sim, book, inert, HAIR) == pytest.approx(median(sim, book, nothing, HAIR), rel=1e-3)
    assert median(sim, book, inert, PRESSURE) == pytest.approx(median(sim, book, nothing, PRESSURE), abs=0.05)
    assert median(sim, book, blocker, HAIR) > 1.05 * median(sim, book, nothing, HAIR)
    # Blocking the receptor leaves DHT alone, and most of the body keeps its androgen signal.
    assert median(sim, book, blocker, DHT) == pytest.approx(median(sim, book, nothing, DHT), rel=0.02)
    assert state(blocker, "scalp_dht") == pytest.approx(1.0, abs=0.02)


def test_an_unknown_target_is_refused_with_a_suggestion():
    with pytest.raises(PatientError, match="androgen_receptor"):
        DrugBook.build([{"name": "x", "actions": {"androgen_recepter": {"effect": -1.0}}}])


def test_a_caller_can_set_the_constants_of_the_body(sim, book):
    usual, _ = sim.create_particles(MAN, [], book, 8, 1)
    changed, _ = sim.create_particles(MAN, [], book, 8, 1, {"hair_density_max": 500.0})
    assert median(sim, book, changed, HAIR) == pytest.approx(2.0 * median(sim, book, usual, HAIR), rel=0.01)
    with pytest.raises(PatientError, match="hair_density_max"):
        sim.create_particles(MAN, [], book, 8, 1, {"hair_density_maxx": 500.0})
    with pytest.raises(PatientError, match="out of range"):
        sim.create_particles(MAN, [], book, 8, 1, {"hair_density_max": -1.0})


def test_a_lasting_condition_and_an_infection_can_be_present_together(sim, book):
    p, _ = sim.create_particles(MAN, HAIR_LOSS + [{"name": "strep_a", "days_since_symptom_onset": 1.0}], book, 8, 1)
    assert median(sim, book, p, "throat_pain_0_10") > 2.0
    assert median(sim, book, p, HAIR) < 200


def test_every_condition_and_target_in_the_knowledge_base_is_wired_in():
    assert set(KNOWLEDGE.conditions) and set(KNOWLEDGE.targets) == set(TARGETS)
    for entry in KNOWLEDGE.conditions.values():
        assert all(name in LAYOUT.by_name for name in entry.get("states", {}))
        assert all(name in KNOWLEDGE.sys_names for name in entry.get("constants", {}))
