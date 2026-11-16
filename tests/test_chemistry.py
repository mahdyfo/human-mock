"""The compound library and the rules about what a molecule could be.

A search will describe compounds that no chemist could make. These tests cover the
checks that say so, and the library of real compounds a search can try instead.
"""

import pytest
from fastapi.testclient import TestClient

from humanmock.api import create_app
from humanmock.chemistry import (
    FEASIBILITY,
    LIBRARY,
    STATUSES,
    check_compound,
    compound_spec,
    course,
    library_listing,
    nearest_compounds,
)
from humanmock.engine import DrugBook
from humanmock.knowledge import KNOWLEDGE, TARGETS
from humanmock.population import PatientError

MAKEABLE = {
    "name": "plausible",
    "mw_g_per_mol": 400.0,
    "logp": 3.0,
    "cl_ref_l_h": 10.0,
    "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 20.0}},
}


@pytest.fixture(scope="module")
def client(sim, tmp_path_factory):
    return TestClient(create_app(sim, tmp_path_factory.mktemp("chem") / "sessions.db"))


# ---- the library ----


def test_every_compound_in_the_library_is_described_completely():
    assert LIBRARY
    for name, entry in LIBRARY.items():
        assert entry["status"] in STATUSES, name
        assert entry["about"] and entry["label"], name
        assert entry["routes"] and entry["typical_dose_mg"] > 0, name
        assert entry["mw_g_per_mol"] > 0 and entry["logp"] is not None, name
        assert set(entry["actions"]) <= set(TARGETS), name
        assert entry["sources"], name


def test_every_real_compound_is_judged_makeable():
    """If a rule rejects a compound that exists, the rule is wrong, not the compound."""
    for entry in library_listing():
        spec = compound_spec(entry["name"]) if entry["where"] == "library" else {
            "name": entry["name"],
            **KNOWLEDGE.drug_meta(entry["name"]),
        }
        judged = check_compound(spec)
        assert judged.makeable, (entry["name"], judged.problems)
        assert not judged.unchecked, (entry["name"], judged.unchecked)


def test_the_listing_covers_the_library_and_the_body():
    listing = {entry["name"]: entry for entry in library_listing()}
    assert set(KNOWLEDGE.drug_names) <= set(listing)
    assert set(LIBRARY) <= set(listing)
    assert listing["finasteride"]["where"] == "body"
    assert listing["clascoterone"]["where"] == "library"
    assert "androgen_receptor" in listing["clascoterone"]["targets"]


def test_a_library_compound_can_be_given_in_the_usual_way():
    events = course("clascoterone", days=30)
    assert events[0]["route"] == "topical"
    assert events[0]["repeat"] == 60 and events[0]["every_hours"] == 12.0
    with pytest.raises(KeyError):
        course("nothing_real", days=1)


def test_a_misspelled_library_compound_suggests_the_right_one():
    with pytest.raises(KeyError, match="spironolactone"):
        compound_spec("spirolactone")


def test_loading_a_library_compound_puts_it_in_a_spare_slot():
    book = DrugBook.build(library=["spironolactone", "bicalutamide"])
    assert book.names[-2:] == ["spironolactone", "bicalutamide"]
    assert book.from_library == ["spironolactone", "bicalutamide"]
    assert all(judged["makeable"] for judged in book.feasibility.values())
    with pytest.raises(PatientError, match="library"):
        DrugBook.build(library=["not_a_compound"])


# ---- could it be made? ----


def test_a_plausible_compound_passes():
    judged = check_compound(MAKEABLE)
    assert judged.makeable and not judged.problems and not judged.unchecked
    assert "Within what small molecules can be" in judged.verdict


def test_a_potency_nothing_has_ever_reached_is_refused():
    floor = FEASIBILITY["properties"]["ec50_nm"]["low"]
    spec = {**MAKEABLE, "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": floor / 100}}}
    judged = check_compound(spec)
    assert not judged.makeable
    assert "nothing has ever reached" in judged.verdict


def test_a_potency_given_in_mg_per_litre_is_judged_the_same_way():
    """The rule is in nanomolar, so it has to convert, which needs the molecular weight."""
    tiny = {**MAKEABLE, "actions": {"androgen_receptor": {"effect": -1.0, "ec50": 1e-9}}}
    assert not check_compound(tiny).makeable


def test_a_molecule_outside_the_range_of_small_molecules_is_refused():
    assert not check_compound({**MAKEABLE, "mw_g_per_mol": 2000.0}).makeable
    assert not check_compound({**MAKEABLE, "logp": 9.0}).makeable
    assert not check_compound({**MAKEABLE, "cl_ref_l_h": 1e4}).makeable


def test_hitting_many_unrelated_targets_potently_is_refused():
    potent = {t: {"effect": -1.0, "ec50_nm": 1.0} for t in TARGETS}
    judged = check_compound({**MAKEABLE, "actions": potent})
    assert not judged.makeable
    assert "more than a molecule can be designed to do" in judged.verdict
    # A few related targets at once is fine, which is what the real drugs here do.
    allowed = FEASIBILITY["selectivity"]["most_targets"]
    fewer = {t: {"effect": -1.0, "ec50_nm": 1.0} for t in list(TARGETS)[:allowed]}
    assert check_compound({**MAKEABLE, "actions": fewer}).makeable


def test_a_compound_that_does_not_say_what_it_is_cannot_be_judged():
    judged = check_compound({"name": "vague", "actions": MAKEABLE["actions"]})
    assert judged.unchecked and "unknown" in judged.verdict
    # Not knowing is not the same as being impossible.
    assert judged.makeable


def test_getting_a_lot_through_skin_needs_a_delivery_system():
    """A large, greasy molecule does not cross skin by itself, however much is applied."""
    heavy = {**MAKEABLE, "mw_g_per_mol": 560.0, "logp": 5.0, "scalp_absorbed": 0.4}
    judged = check_compound(heavy)
    assert judged.makeable and judged.notes
    assert "delivery system" in judged.verdict
    assert check_compound({**heavy, "scalp_absorbed": 0.02}).notes == []


def test_the_nearest_real_compound_to_an_idea_is_reported():
    scalp_blocker = {
        "name": "idea",
        "mw_g_per_mol": 400.0,
        "logp": 3.0,
        "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 40.0}},
    }
    nearest = nearest_compounds(scalp_blocker)
    assert nearest[0]["name"] == "clascoterone"
    assert nearest[0]["status"] == "approved"
    assert nearest[0]["how_close"] < 1.0
    assert len(nearest) == 3
    # An idea built on a different mechanism finds a different neighbour.
    opener = {**scalp_blocker, "actions": {"katp_channel": {"effect": 3.0, "ec50_nm": 500.0}}}
    assert nearest_compounds(opener)[0]["name"] in ("minoxidil", "cromakalim", "pinacidil")


# ---- through the API ----


def test_the_api_lists_every_compound_that_can_be_tried(client):
    body = client.get("/v1/compounds").json()
    names = {entry["name"] for entry in body["compounds"]}
    assert "clascoterone" in names and "finasteride" in names
    assert "not been re-verified" in body["note"]
    entry = next(e for e in body["compounds"] if e["name"] == "clascoterone")
    assert entry["typical_dose_mg"] and entry["routes"] == ["topical"]


def test_the_api_judges_a_compound_without_simulating_anything(client):
    good = client.post("/v1/compounds/judge", json=MAKEABLE)
    assert good.status_code == 200, good.text
    assert good.json()["feasibility"]["makeable"] is True
    assert good.json()["nearest_real_compounds"][0]["name"] == "clascoterone"

    dream = {**MAKEABLE, "actions": {t: {"effect": -1.0, "ec50_nm": 0.05} for t in TARGETS}}
    judged = client.post("/v1/compounds/judge", json=dream).json()["feasibility"]
    assert judged["makeable"] is False and judged["problems"]


def test_a_session_warns_when_a_compound_could_not_be_made(client):
    dream = {
        "name": "dream",
        "mw_g_per_mol": 400.0,
        "logp": 3.0,
        "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 0.0001}},
    }
    created = client.post("/v1/sessions", json={"custom_drugs": [dream], "people": 4, "seed": 1})
    assert created.status_code == 201, created.text
    sid = created.json()["session_id"]
    result = client.post(
        f"/v1/sessions/{sid}/step", json={"duration": "1d", "events": [{"drug": "dream", "dose_mg": 1}]}
    ).json()
    text = " ".join(result["warnings"])
    assert "not something chemistry could make" in text and "nothing has ever reached" in text


def test_a_session_says_a_library_compound_is_real_but_unverified(client):
    created = client.post("/v1/sessions", json={"library": ["cromakalim"], "people": 4, "seed": 1})
    sid = created.json()["session_id"]
    result = client.post(
        f"/v1/sessions/{sid}/step", json={"duration": "1d", "events": [{"drug": "cromakalim", "dose_mg": 1}]}
    ).json()
    text = " ".join(result["warnings"])
    assert "real compound, tool compound" in text and "not been re-verified" in text


def test_an_experiment_reports_whether_each_arm_could_be_made(client):
    dream = {**MAKEABLE, "name": "dream", "actions": {"androgen_receptor": {"effect": -1.0, "ec50_nm": 0.0001}}}
    body = {
        "patient": {"age_years": 35, "sex": "male"},
        "conditions": [{"name": "pattern_hair_loss"}],
        "duration": "10d",
        "people": 4,
        "seed": 1,
        "arms": [
            {"name": "real", "library": ["clascoterone"], "events": [{"drug": "clascoterone", "dose_mg": 50, "route": "topical"}]},
            {"name": "dream", "compounds": [dream], "events": [{"drug": "dream", "dose_mg": 1}]},
        ],
    }
    arms = {arm["name"]: arm for arm in client.post("/v1/experiments", json=body).json()["arms"]}
    assert arms["real"]["compounds"]["clascoterone"]["makeable"] is True
    assert arms["dream"]["compounds"]["dream"]["makeable"] is False
    assert "compounds" not in arms["control"]


def test_the_design_space_publishes_the_rules_a_search_must_stay_inside(client):
    space = client.get("/v1/design_space").json()
    rules = space["feasibility"]
    assert rules["properties"]["mw_g_per_mol"]["high"] >= 500
    assert rules["properties"]["ec50_nm"]["low"] > 0
    assert rules["selectivity"]["most_targets"] >= 1
    assert rules["skin"]["logp_high"] > rules["skin"]["logp_low"]
    assert all(entry.get("source") for entry in rules["properties"].values())
    assert "clascoterone" in space["library"]
    # A search needs the potency field to be listed, or it cannot use nanomolar at all.
    assert "ec50_nm" in space["compound"]["action"]
    assert space["compound"]["parameters"]["mw_g_per_mol"]["max"] > 0
