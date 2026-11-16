# Searching for a hair loss treatment

Two searches, judged the same way, so their answers can be compared. Both need no
server and take about a minute.

```powershell
python examples/search_for_a_treatment/screen_real_compounds.py
python examples/search_for_a_treatment/genetic_search.py
```

Add `--url http://127.0.0.1:8000` to either one to use a running server instead.

## Try what already exists first

`screen_real_compounds.py` gives every compound the simulator knows about, the way it
is normally given, for six months, and ranks them. Fifteen of them act on something
this body models: the two approved hair drugs, four more androgen receptor blockers
approved for other things, three potassium channel openers, two prostaglandin agonists
approved as eye drops, and two scalp preparations.

This is the question to ask before inventing anything. In the model as it stands,
clascoterone on the scalp comes out ahead of both approved hair drugs, which is a real
compound, approved for acne, and already in trials for hair loss.

## Then invent something

`genetic_search.py` describes compounds by what they do, tries a generation of them
side by side, keeps the best and breeds from them.

Every compound it writes down is one chemistry could make. It samples inside the limits
the server publishes at `GET /v1/design_space`:

- a molecular weight and a logP in the range small molecules occupy
- a potency no better than anything ever achieved
- no more unrelated targets hit potently at once than a molecule can be designed for

At the end it asks `POST /v1/compounds/judge` whether the winner is makeable, and which
real compounds come closest to it. Then it runs the winner against finasteride and
against the best real compound, on virtual people the search never saw.

## What the objective says

`scenario.py` holds it, and both searches use it.

```python
OBJECTIVE = {
    "weights": {"hair_density_per_cm2": 1.0},
    "stay_close": {
        "systolic_pressure_mmhg": 1.5,
        "heart_rate_bpm": 1.0,
        "potassium_mmol_l": 20.0,
        "androgen_signal_pct": 0.3,
        "toxicity_index_0_1": 100.0,
    },
}
```

Hair is the only thing worth points. Everything else is a price: the score loses that
weight for every unit a person moves away from where they would be untreated, in either
direction.

The direction matters. An earlier version of this example rewarded a high androgen
signal instead, and the search answered with a compound that raised it fivefold and lost
hair. Rewarding a side effect for moving one way invites a search to push it that way.

## What this cannot do

- **It cannot find a mechanism that is not in the model.** The body has seven targets,
  so a search here recombines seven known ideas. Nothing else can appear, however long
  it runs. Widening it means [adding a target](../../CONTRIBUTING.md#add-a-target),
  with the organs that respond to it, including the ones where the response is unwanted.
- **It cannot tell you a molecule exists.** It describes what a molecule would have to
  do. Whether any molecule does that, and what else it would do, is a separate question
  that this project does not answer.
- **The hair biology has no training data.** Its constants were set by hand so that
  finasteride and an untreated course land near published trial figures. Everything else
  about it is an assumption, and `humanmock evidence` lists each one.
- **A score is not a result.** A search is drawn to wherever the model is wrong. While
  this example was being written the search found that driving the mineralocorticoid
  receptor cost nothing, because the organ only modelled what happens when it is
  blocked. That was a bug in the body, and the search found it in ten generations.
  Treat every high score as a hypothesis for a laboratory.
