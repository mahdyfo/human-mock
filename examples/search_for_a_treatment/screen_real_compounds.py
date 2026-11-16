"""Tries every real compound the simulator knows about, side by side, on the same people.

This is the question to ask before inventing anything: does something that already
exists help? Each compound is given the way it is normally given, for six months.

    python examples/search_for_a_treatment/screen_real_compounds.py

Add --url http://127.0.0.1:8000 to use a running server instead.
"""

from __future__ import annotations

import argparse

from scenario import WARNING, connect, run, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", help="A running humanmock server. Leave out to run a body inside this process.")
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--people", type=int, default=8, help="Virtual people per compound.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--status", nargs="*", default=None, help="Only compounds with these statuses.")
    args = parser.parse_args()

    client = connect(args.url)
    catalogue = client.get("/v1/compounds").json()["compounds"]

    arms = []
    skipped = []
    for entry in catalogue:
        if not entry["targets"]:
            skipped.append((entry["name"], "acts on nothing this body models"))
            continue
        if args.status and entry["status"] not in args.status:
            continue
        if not entry["typical_dose_mg"]:
            skipped.append((entry["name"], "no typical dose is recorded"))
            continue
        route = entry["routes"][0]
        every = float(entry["typical_every_hours"])
        arms.append(
            {
                "name": f"{entry['name']} {entry['typical_dose_mg']:g} mg {route}",
                "library": [entry["name"]] if entry["where"] == "library" else [],
                "events": [
                    {
                        "drug": entry["name"],
                        "dose_mg": float(entry["typical_dose_mg"]),
                        "route": route,
                        "at_hours": 0.0,
                        "repeat": max(1, int(args.days * 24.0 / every)),
                        "every_hours": every,
                    }
                ],
            }
        )

    print(f"Screening {len(arms)} compounds for {args.days} days on {args.people} virtual people each.\n")
    outcome = run(client, arms, args.days, args.people, args.seed)
    print(table(outcome["arms"]))

    if skipped:
        print("\nNot tried:")
        for name, why in skipped:
            print(f"  {name}: {why}")

    statuses = {entry["name"]: entry["status"] for entry in catalogue}
    unapproved = sorted(n for n, s in statuses.items() if s != "approved")
    print(f"\n{WARNING}")
    print(
        "Compounds here that are not approved for anything, and so have no safety record in people: "
        + (", ".join(unapproved) if unapproved else "none")
        + "."
    )
    print(
        "An approved status means the compound is approved for something, which is often not hair. Several of "
        "these harm the liver or the hormonal system at the doses shown."
    )


if __name__ == "__main__":
    main()
