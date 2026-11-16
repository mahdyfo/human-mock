"""A genetic algorithm that searches for a hair loss compound that could actually be made.

It invents compounds, tries a whole generation of them side by side on copies of the
same virtual people, keeps the best, and breeds the next generation from them.

Every compound it describes is a molecule chemistry could produce. The search samples
inside the limits the server publishes at /v1/design_space: molecular weight, how
fat-loving the molecule is, potency no better than anything ever achieved, and no more
unrelated targets hit potently at once than a molecule can be designed for. At the end
it asks the server whether the winner is makeable, and which real compounds come closest.

    python examples/search_for_a_treatment/genetic_search.py

Add --url http://127.0.0.1:8000 to use a running server instead.

What it finds is what the model rewards. Read the note it prints at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any

from scenario import SHOWN, WARNING, connect, run, table

# How the search may vary a compound. Each range sits inside what the server says is
# possible, so a candidate is makeable by construction rather than by luck.
SPREAD = {
    "mw_g_per_mol": (200.0, 550.0),
    "logp": (0.5, 4.5),
    "cl_ref_l_h": (0.5, 150.0),
    "v_l_per_kg": (0.1, 15.0),
    "scalp_absorbed": (0.01, 0.4),
    "dose_mg": (0.05, 200.0),
}
EFFECT = (-1.0, 3.0)
EC50_NM = (0.05, 20000.0)
LOG_SCALED = ("cl_ref_l_h", "v_l_per_kg", "scalp_absorbed", "dose_mg", "mw_g_per_mol")


def _spread(value: float, low: float, high: float, log: bool = False) -> float:
    if log:
        return math.exp(math.log(low) + value * (math.log(high) - math.log(low)))
    return low + value * (high - low)


class Search:
    """A candidate is a list of numbers between 0 and 1, one per gene."""

    def __init__(self, targets: list[str], rules: dict[str, Any], rng: random.Random):
        self.targets = targets
        self.rng = rng
        self.potent_nm = float(rules["selectivity"]["potent_nm"])
        self.most_targets = int(rules["selectivity"]["most_targets"])
        self.genes = ["on_scalp", *SPREAD] + [f"{t}:{part}" for t in targets for part in ("effect", "ec50")]

    def random(self) -> list[float]:
        return [self.rng.random() for _ in self.genes]

    def breed(self, mother: list[float], father: list[float], mutation: float) -> list[float]:
        child = [m if self.rng.random() < 0.5 else f for m, f in zip(mother, father)]
        return [min(1.0, max(0.0, g + self.rng.gauss(0.0, 0.15))) if self.rng.random() < mutation else g for g in child]

    def compound(self, candidate: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Turns a candidate into a compound and the dose to give it at."""
        gene = dict(zip(self.genes, candidate))
        compound: dict[str, Any] = {"name": "candidate", "actions": {}}
        for name, (low, high) in SPREAD.items():
            if name == "dose_mg":
                continue
            compound[name] = round(_spread(gene[name], low, high, name in LOG_SCALED), 4)

        wanted = []
        for target in self.targets:
            effect = _spread(gene[f"{target}:effect"], *EFFECT)
            if abs(effect) < 0.1:
                continue  # A compound that barely touches a target is described as not touching it.
            wanted.append((_spread(gene[f"{target}:ec50"], *EC50_NM, True), target, effect))

        # A real molecule cannot be potent on many unrelated targets at once. The
        # strongest few keep their potency, and the rest are weakened to what is possible.
        wanted.sort()
        for rank, (ec50_nm, target, effect) in enumerate(wanted):
            if rank >= self.most_targets:
                ec50_nm = max(ec50_nm, self.potent_nm * 1.5)
            compound["actions"][target] = {"effect": round(effect, 3), "ec50_nm": float(f"{ec50_nm:.3g}")}

        dose = {
            "drug": "candidate",
            "dose_mg": round(_spread(gene["dose_mg"], *SPREAD["dose_mg"], True), 3),
            "route": "topical" if gene["on_scalp"] > 0.5 else "oral",
            "at_hours": 0.0,
        }
        return compound, dose

    def arm(self, name: str, candidate: list[float], days: int) -> dict[str, Any]:
        compound, dose = self.compound(candidate)
        return {"name": name, "compounds": [compound], "events": [{**dose, "repeat": days, "every_hours": 24}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", help="A running humanmock server. Leave out to run a body inside this process.")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--days", type=int, default=180, help="How long each candidate is taken for.")
    parser.add_argument("--people", type=int, default=6, help="Virtual people per candidate.")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    client = connect(args.url)
    space = client.get("/v1/design_space").json()
    search = Search(list(space["targets"]), space["feasibility"], random.Random(args.seed))
    print(f"Searching {len(search.genes)} numbers per compound, across targets: {', '.join(search.targets)}.")
    print("Every candidate stays inside what the server says a small molecule can be.\n")

    population = [search.random() for _ in range(args.population)]
    best: tuple[float, list[float]] = (-math.inf, population[0])
    for generation in range(1, args.generations + 1):
        arms = [search.arm(f"c{k}", candidate, args.days) for k, candidate in enumerate(population)]
        # The same seed every time gives the same people, so candidates differ only by what they are.
        outcome = run(client, arms, args.days, args.people, args.seed)
        scores = [arm["score_vs_control"] for arm in outcome["arms"][1:]]
        ranked = sorted(zip(scores, population), key=lambda pair: -(pair[0] if pair[0] is not None else -math.inf))
        if ranked[0][0] is not None and ranked[0][0] > best[0]:
            best = ranked[0]
        print(f"Generation {generation:2d}: best this time {ranked[0][0]:+.1f}, best so far {best[0]:+.1f}")

        parents = [candidate for _, candidate in ranked[: max(2, args.population // 3)]]
        population = parents[:2] + [
            search.breed(search.rng.choice(parents), search.rng.choice(parents), mutation=0.3)
            for _ in range(args.population - 2)
        ]

    # Judge the winner, then run it against real compounds on people it never saw.
    compound, dose = search.compound(best[1])
    verdict = client.post("/v1/compounds/judge", json=compound).json()
    print("\nThe compound it found:")
    print(json.dumps({"compound": compound, "dose": dose}, indent=2))
    print(f"\nCould it be made?  {verdict['feasibility']['verdict']}")
    print("Closest real compounds:")
    for near in verdict["nearest_real_compounds"]:
        print(f"  {near['label']} ({near['status'].replace('_', ' ')}), distance {near['how_close']}")

    rivals = [
        {"name": "search result", "compounds": [compound], "events": [{**dose, "repeat": args.days, "every_hours": 24}]},
        {
            "name": "finasteride 1 mg",
            "events": [{"drug": "finasteride", "dose_mg": 1, "at_hours": 0.0, "repeat": args.days, "every_hours": 24}],
        },
        {
            "name": "clascoterone on the scalp",
            "library": ["clascoterone"],
            "events": [
                {
                    "drug": "clascoterone",
                    "dose_mg": 50,
                    "route": "topical",
                    "at_hours": 0.0,
                    "repeat": args.days * 2,
                    "every_hours": 12,
                }
            ],
        },
    ]
    final = run(client, rivals, args.days, max(args.people, 16), args.seed + 1000)
    print(f"\nAfter {args.days} days, on new virtual people:")
    print(table(final["arms"], SHOWN))
    print(f"\n{WARNING}")
    print(
        f"This body has {len(search.targets)} targets, so the search can only recombine ideas already in it. "
        "Finding a mechanism nobody has put in needs more biology in the model, backed by data."
    )


if __name__ == "__main__":
    main()
