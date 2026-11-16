"""Experiments: many treatments side by side on the same people, and what a search needs to use them."""

import pytest
from fastapi.testclient import TestClient

from humanmock.api import create_app

HAIR = "hair_density_per_cm2"
PRESSURE = "systolic_pressure_mmhg"
SCENARIO = {
    "patient": {"age_years": 35, "sex": "male", "weight_kg": 78},
    "conditions": [{"name": "pattern_hair_loss", "severity": 0.5}],
    "people": 4,
    "seed": 3,
    "duration": "60d",
}
DAILY = {"repeat": 60, "every_hours": 24}
BLOCKER = {
    "name": "candidate",
    "cl_ref_l_h": 2.0,
    "actions": {"five_alpha_reductase_2": {"effect": -1.0, "ec50": 0.001}, "five_alpha_reductase_1": {"effect": -1.0, "ec50": 0.001}},
}
ARMS = [
    {"name": "finasteride", "events": [{"drug": "finasteride", "dose_mg": 1, **DAILY}]},
    {"name": "candidate", "compounds": [BLOCKER], "events": [{"drug": "candidate", "dose_mg": 5, **DAILY}]},
    {"name": "minoxidil by mouth", "events": [{"drug": "minoxidil", "dose_mg": 40, **DAILY}]},
]


@pytest.fixture(scope="module")
def client(sim, tmp_path_factory):
    return TestClient(create_app(sim, tmp_path_factory.mktemp("db") / "sessions.db"))


@pytest.fixture(scope="module")
def outcome(client):
    body = {**SCENARIO, "arms": ARMS, "sample_every": "30d", "objective": {"weights": {HAIR: 1.0, PRESSURE: 2.0}}}
    response = client.post("/v1/experiments", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_an_experiment_scores_every_arm_against_a_control(outcome):
    arms = {arm["name"]: arm for arm in outcome["arms"]}
    assert list(arms) == ["control", "finasteride", "candidate", "minoxidil by mouth"]
    assert outcome["times_hours"] == [720.0, 1440.0]
    assert arms["control"]["score_vs_control"] == 0
    assert arms["finasteride"]["score_vs_control"] > 0
    assert arms["candidate"]["final"]["mean"]["serum_dht_ng_dl"] < arms["finasteride"]["final"]["mean"]["serum_dht_ng_dl"]
    assert len(arms["candidate"]["trajectory"][HAIR]) == 2
    assert "candidate" in arms["candidate"]["final"]["drug_levels_mg_l"]
    assert arms["control"]["final"]["drug_levels_mg_l"] == {}


def test_a_side_effect_counts_against_an_arm(outcome):
    """Minoxidil by mouth at a high dose grows hair, and its fall in blood pressure costs more than that gains."""
    arms = {arm["name"]: arm for arm in outcome["arms"]}
    assert arms["minoxidil by mouth"]["final"]["mean"][HAIR] > arms["control"]["final"]["mean"][HAIR]
    assert arms["minoxidil by mouth"]["score_vs_control"] < 0
    assert outcome["best_arm"] in ("finasteride", "candidate")


def test_a_side_effect_is_priced_by_how_far_it_moves_a_person_in_either_direction(client):
    """Rewarding a side effect measure for rising would let a search win by pushing it up."""
    activator = {"name": "c", "cl_ref_l_h": 2.0, "actions": {"androgen_receptor": {"effect": 3.0, "ec50": 0.001}}}
    blocker = {"name": "c", "cl_ref_l_h": 2.0, "actions": {"androgen_receptor": {"effect": -0.75, "ec50": 0.001}}}
    arms = [
        {"name": name, "compounds": [compound], "events": [{"drug": "c", "dose_mg": 5, **DAILY}]}
        for name, compound in (("activator", activator), ("blocker", blocker))
    ]
    body = {**SCENARIO, "arms": arms, "objective": {"stay_close": {"androgen_signal_pct": 1.0}}}
    scores = {arm["name"]: arm["score"] for arm in client.post("/v1/experiments", json=body).json()["arms"]}
    assert scores["control"] == 0
    assert scores["blocker"] == pytest.approx(-75, abs=3)
    assert scores["activator"] == pytest.approx(-300, abs=10)
    without_control = client.post("/v1/experiments", json={**body, "control": False})
    assert without_control.status_code == 422 and "control" in without_control.json()["detail"]


def test_an_experiment_says_what_its_scores_are_worth(outcome):
    assert "hypothesis" in " ".join(outcome["notes"])
    assert outcome["support"]["within_training_support"] is False
    assert outcome["model"]["status"] == "prior_only"


def test_every_arm_gets_the_same_people(client, outcome):
    """The control arm must match a session with the same seed, or arms could differ by luck."""
    session = client.post("/v1/sessions", json={k: SCENARIO[k] for k in ("patient", "conditions", "people", "seed")}).json()
    later = client.post(f"/v1/sessions/{session['session_id']}/step", json={"duration": "60d"}).json()
    control = outcome["arms"][0]["final"]
    assert control["observations"][HAIR] == later["observations"][HAIR]
    again = client.post("/v1/experiments", json={**SCENARIO, "arms": ARMS[:1]}).json()
    assert again["arms"][1]["final"]["observations"] == outcome["arms"][1]["final"]["observations"]
    assert "score" not in again["arms"][1] and again["best_arm"] is None


def test_a_bad_experiment_explains_itself(client):
    def refused(**changes):
        response = client.post("/v1/experiments", json={**SCENARIO, "arms": ARMS[:1], **changes})
        assert response.status_code == 422, response.text
        return str(response.json()["detail"])

    assert "hair_density_per_cm2" in refused(objective={"weights": {"hair_density": 1.0}})
    assert "own name" in refused(arms=[ARMS[0], ARMS[0]])
    assert "own name" in refused(arms=[{"name": "control"}])
    assert "person-hours" in refused(people=256, duration="366d", arms=[{"name": str(k)} for k in range(100)])
    unknown_target = {"name": "x", "compounds": [{"name": "c", "actions": {"androgen_recepter": {"effect": -1}}}]}
    assert "androgen_receptor" in refused(arms=[unknown_target])
    assert "outside" in refused(arms=[{"name": "x", "events": [{"drug": "finasteride", "dose_mg": 1, "at_hours": 5000}]}])
    refused(arms=[{"name": "x", "compounds": [{"name": "c", "actions": {"katp_channel": {"effect": 99}}}]}])


def test_the_design_space_tells_a_search_what_it_can_set(client):
    space = client.get("/v1/design_space").json()
    assert space["compound"]["parameters"]["cl_ref_l_h"]["max"] == 500
    effect = space["compound"]["action"]["effect"]
    assert (effect["min"], effect["max"]) == (-1.0, 10.0) and effect["note"]
    assert "katp_channel" in space["targets"] and space["targets"]["katp_channel"]["note"]
    assert space["physiology"]["k_heal"]["value"] > 0 and space["physiology"]["k_heal"]["source"]
    assert space["conditions"]["pattern_hair_loss"]["kind"] == "lasting"
    assert space["conditions"]["strep_a"]["kind"] == "infection"
    assert HAIR in space["measurements"] and "topical" in space["routes"]


def test_a_session_can_hold_a_lasting_condition_and_changed_constants(client):
    body = {
        "patient": SCENARIO["patient"],
        "conditions": SCENARIO["conditions"],
        "physiology": {"hair_density_max": 500.0},
        "custom_drugs": [BLOCKER],
        "people": 4,
        "seed": 3,
    }
    created = client.post("/v1/sessions", json=body)
    assert created.status_code == 201, created.text
    sid = created.json()["session_id"]
    step = client.post(
        f"/v1/sessions/{sid}/step",
        json={"duration": "30d", "events": [{"drug": "minoxidil", "dose_mg": 50, "route": "topical", "repeat": 60, "every_hours": 12}]},
    )
    assert step.status_code == 200, step.text
    assert step.json()["observations"][HAIR]["p50"] > 250
    assert client.get(f"/v1/sessions/{sid}").json()["physiology"] == {"hair_density_max": 500.0}
    # New people for the same description keep the changed constants.
    again = client.post(f"/v1/sessions/{sid}/reset", json={"new_people": True, "seed": 4}).json()
    assert again["observations"][HAIR]["p50"] > 250
    assert client.post("/v1/sessions", json={**body, "physiology": {"hair_density_maxx": 1}}).status_code == 422


def test_the_catalog_lists_targets_and_lasting_conditions_for_the_page(client):
    catalog = client.get("/v1/catalog").json()
    assert "pattern_hair_loss" in catalog["conditions"] and catalog["lasting_conditions"] == ["pattern_hair_loss"]
    assert catalog["targets"]["androgen_receptor"] == "Androgen receptor"
    assert "finasteride" in catalog["drugs"] and "scalp_absorbed" in catalog["custom_drug_parameters"]
    hair = next(o for o in catalog["organs"] if o["name"] == "hair")
    assert hair["measurements"][0]["body_part"] == "head"


def test_a_potent_drug_at_a_tiny_level_is_still_reported(client):
    """Finasteride acts at a few micrograms per litre, which must not round to nothing."""
    sid = client.post("/v1/sessions", json={"patient": SCENARIO["patient"], "people": 4, "seed": 1}).json()["session_id"]
    result = client.post(f"/v1/sessions/{sid}/step", json={"duration": "2h", "events": [{"drug": "finasteride", "dose_mg": 1}]}).json()
    assert 0.003 < result["drug_levels_mg_l"]["finasteride"]["p50"] < 0.02  # The label reports a peak near 0.009 mg/L.
