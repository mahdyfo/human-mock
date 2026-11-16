"""The shared setup both searches use: who is being treated, and what counts as better.

Importing this keeps the screen of real compounds and the genetic search honest about
each other. They are judged the same way, so their results can be compared.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import httpx

SCENARIO: dict[str, Any] = {
    "patient": {"age_years": 35, "sex": "male", "weight_kg": 78},
    "conditions": [{"name": "pattern_hair_loss", "severity": 0.5}],
}

# Hair is the goal. Everything under stay_close is a price: the score loses that weight
# for each unit a person moves away from where they would be with no treatment, in
# either direction. Rewarding a side effect measure for going up as well as punishing
# it for going down would let a search win by pushing it up.
OBJECTIVE: dict[str, Any] = {
    "weights": {"hair_density_per_cm2": 1.0},
    "stay_close": {
        "systolic_pressure_mmhg": 1.5,
        "heart_rate_bpm": 1.0,
        "potassium_mmol_l": 20.0,
        "androgen_signal_pct": 0.3,
        "toxicity_index_0_1": 100.0,
    },
}
SHOWN: list[str] = [*OBJECTIVE["weights"], *OBJECTIVE["stay_close"]]


def connect(url: str | None) -> httpx.Client:
    """A running server, or a body inside this process."""
    if url:
        return httpx.Client(base_url=url, timeout=1800)
    from fastapi.testclient import TestClient

    from humanmock.api import create_app

    # Experiments store nothing, but the app still wants somewhere to keep sessions.
    database = Path(tempfile.mkdtemp(prefix="humanmock-search-")) / "sessions.db"
    return TestClient(create_app(database=database))


def run(client: httpx.Client, arms: list[dict], days: int, people: int, seed: int) -> dict:
    """Runs every arm on copies of the same people and scores them."""
    body = {
        **SCENARIO,
        "arms": arms,
        "duration": f"{days}d",
        "people": people,
        "seed": seed,
        "objective": OBJECTIVE,
    }
    response = client.post("/v1/experiments", json=body)
    if response.status_code != 200:
        raise SystemExit(f"The experiment was refused: {response.text}")
    return response.json()


def table(arms: list[dict], names: list[str] = SHOWN) -> str:
    """One line per arm, with the measurements that the score is made of."""
    width = max(len(arm["name"]) for arm in arms) + 2
    lines = [f"{'':{width}}" + "".join(f"{name[:17]:>19s}" for name in names) + f"{'score':>9s}"]
    for arm in sorted(arms, key=lambda a: -(a.get("score_vs_control") or -1e18)):
        if arm.get("final") is None:
            lines.append(f"{arm['name']:{width}}" + "  did not finish")
            continue
        values = "".join(f"{arm['final']['mean'][name]:19.2f}" for name in names)
        lines.append(f"{arm['name']:{width}}" + values + f"{arm.get('score_vs_control', 0.0):+9.1f}")
    return "\n".join(lines)


WARNING = (
    "A score says how a treatment behaves in this model, and nothing about a real body. The hair part of this "
    "model has no training data at all: its constants were set by hand so that finasteride and an untreated "
    "course land near published trial numbers. Treat anything here as a hypothesis to take to a laboratory."
)
