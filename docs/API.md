# Using the API

Everything the web page does goes through this API, so a script or an AI agent can do
the same. Sessions remember the body between calls until you reset them.

## Start the server

```powershell
humanmock serve
```

It listens on `http://127.0.0.1:8000`. Add `--port` to choose another. Interactive
documentation is at `/docs` on the same address. `humanmock start` runs the same API
behind the web page.

## Create a session and move time forward

Create a session. Every patient field is optional.

```bash
curl -X POST http://127.0.0.1:8000/v1/sessions -H "content-type: application/json" -d '{
  "patient": {"age_years": 30, "sex": "male", "weight_kg": 75},
  "conditions": [{"name": "strep_a", "days_since_symptom_onset": 1}],
  "people": 64,
  "seed": 42
}'
```

Give a dose and move forward one hour. Use the `session_id` from the response.

```bash
curl -X POST http://127.0.0.1:8000/v1/sessions/SESSION_ID/step -H "content-type: application/json" -d '{
  "duration": "1h",
  "events": [{"drug": "amoxicillin", "dose_mg": 500}]
}'
```

After one hour the drug is in the blood and bacteria are falling, but symptoms have
hardly moved. Keep calling with `"duration": "8h"` and the same dose to follow a
course of treatment, or send a whole schedule in one call:

```json
{"duration": "10d", "events": [{"drug": "amoxicillin", "dose_mg": 500, "repeat": 30, "every_hours": 8}]}
```

## What a response holds

Each response reports the spread across the virtual people:

```json
{
  "session_id": "s_a1d50c3d551c0aef",
  "step": 10,
  "time_hours": 72.0,
  "virtual_people": 64,
  "failed_virtual_people": 0,
  "observations": {
    "temperature_c": {"p10": 36.7, "p50": 36.9, "p90": 37.2},
    "throat_pain_0_10": {"p10": 1.4, "p50": 2.3, "p90": 3.4}
  },
  "drug_levels_mg_l": {"amoxicillin": {"p10": 0.1, "p50": 0.17, "p90": 0.3}},
  "share_of_people": {"sore_throat": 0.58, "fever": 0.0, "culture_positive": 0.0},
  "warnings": [],
  "support": {"within_training_support": false, "reasons": ["The model has not been trained on data yet."]},
  "model": {"id": "prior-v1", "status": "prior_only", "note": "..."}
}
```

This example is abbreviated and its numbers are illustrative. `p10`, `p50`, and `p90`
are the 10th, 50th, and 90th percentiles across the virtual people. `support` says
whether the request stays within what the model was trained on.

Add `"include_internal": true` to a step to see hidden states such as bacterial load and
immune activation.

## Endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/sessions` | Create a session |
| `POST /v1/sessions/{id}/step` | Apply events and move time forward |
| `GET /v1/sessions/{id}` | Read the current state |
| `POST /v1/sessions/{id}/reset` | Forget everything after `to_step`, which defaults to the start |
| `POST /v1/sessions/{id}/fork` | Copy a session to try something else on identical bodies |
| `GET /v1/sessions/{id}/history` | Read every step so far |
| `DELETE /v1/sessions/{id}` | Delete a session |
| `GET /v1/sessions` | List sessions |
| `POST /v1/experiments` | Try many treatments side by side on the same people |
| `GET /v1/compounds` | List every real compound that can be tried |
| `POST /v1/compounds/judge` | Ask whether a described compound could be made, and what it resembles |
| `GET /v1/design_space` | List everything that can be set, with its limits |
| `GET /v1/catalog` | List drugs, conditions, and measurements |
| `GET /v1/model` | Describe the loaded model and its training data |

## Reset options

```json
{"to_step": 0}
{"to_step": 3}
{"new_people": true, "seed": 7}
```

The first returns to the start with the same virtual people. The second rewinds to
step 3. The third draws new virtual people from the same description.

## A hypothetical compound

Describe a compound by mechanism when you create the session. It has two parts: how
the body handles it, and what it does.

```json
{
  "conditions": [{"name": "pattern_hair_loss", "severity": 0.5}],
  "custom_drugs": [{
    "name": "candidate_x",
    "ka": 1.0, "v_l_per_kg": 0.5, "cl_ref_l_h": 10, "scalp_absorbed": 0.05,
    "actions": {
      "androgen_receptor": {"effect": -0.9, "ec50": 0.01},
      "katp_channel": {"effect": 1.5, "ec50": 0.2}
    }
  }]
}
```

An action names a target and says how the compound changes its activity. An `effect`
of -1 blocks the target completely at a high enough level, 0 leaves it alone, and 1
doubles its activity. `ec50_nm` is the potency in nanomolar, measured against unbound
drug, which is the same kind of number a laboratory reports. Give `mw_g_per_mol` with
it, or use `ec50` in mg per litre instead.

A compound that binds irreversibly gives `k_inact` in place of an effect. It then
destroys the target, and the body has to make more, so it keeps working long after the
drug itself has gone. Finasteride and dutasteride work this way.

A compound that kills bacteria uses `kill_emax` and `kill_ec50` instead, because
bacteria are not a target in the body.

Give it with `"route": "topical"` to put it on the scalp. Scalp follicles then see far
more of it than the rest of the body does.

Results for a hypothetical compound only restate the parameters you supplied. They are
hypotheses, never evidence that such a compound would work.

## A different body

Set any constant of the body when you create the session. `GET /v1/design_space` lists
them with their usual values.

```json
{"conditions": [{"name": "strep_a"}], "physiology": {"k_heal": 0.05, "fever_max": 1.5}}
```

## Experiments: many treatments side by side

An experiment runs many treatments at once. Every arm gets copies of the same virtual
people, so two arms differ only by their treatment. Nothing is stored.

```bash
curl -X POST http://127.0.0.1:8000/v1/experiments -H "content-type: application/json" -d '{
  "patient": {"age_years": 35, "sex": "male"},
  "conditions": [{"name": "pattern_hair_loss"}],
  "duration": "180d",
  "people": 16,
  "arms": [
    {"name": "finasteride", "events": [{"drug": "finasteride", "dose_mg": 1, "repeat": 180, "every_hours": 24}]},
    {"name": "my idea",
     "compounds": [{"name": "x", "scalp_absorbed": 0.05, "actions": {"androgen_receptor": {"effect": -1, "ec50": 0.001}}}],
     "events": [{"drug": "x", "dose_mg": 10, "route": "topical", "repeat": 180, "every_hours": 24}]}
  ],
  "objective": {
    "weights": {"hair_density_per_cm2": 1.0},
    "stay_close": {"systolic_pressure_mmhg": 1.5, "androgen_signal_pct": 0.3}
  }
}'
```

The response gives each arm its measurements, a `score`, and `score_vs_control`, which
compares it with an arm that received nothing. `weights` reward a measurement for
being high. `stay_close` takes points away for every unit a person moves from where
they would be untreated, in either direction, which is how to price a side effect.

`GET /v1/design_space` tells a program everything it can set: each compound parameter
with its limits, each target, each constant of the body, and each measurement.

A complete genetic algorithm that uses this is in
[examples/search_for_a_treatment/](../examples/search_for_a_treatment/).

Take care with the objective. An optimiser is drawn to wherever the model or the
objective is wrong. An early version of that example rewarded a high androgen signal,
and the search answered with a compound that raised it fivefold and lost hair. A later
one found that driving the salt receptor cost nothing, because the organ only modelled
what happens when it is blocked. That was a bug in the body, and the search found it.

## Could it be made, and does it already exist?

A search will happily describe a molecule nobody could ever produce. Ask about anything
it produces:

```bash
curl -X POST http://127.0.0.1:8000/v1/compounds/judge -H "content-type: application/json" -d '{
  "name": "idea", "mw_g_per_mol": 400, "logp": 3.0,
  "actions": {"androgen_receptor": {"effect": -1, "ec50_nm": 40}}
}'
```

The answer says whether it is within what small molecules can be, and which real
compounds come closest to doing the same thing. The limits it uses are published at
`GET /v1/design_space` under `feasibility`, so a search can stay inside them from the
start rather than being told afterwards.

`GET /v1/compounds` lists the real compounds, with how far each one has got, how it is
normally given, and which targets it acts on. Name one under `library` in a session or
an arm to try it:

```json
{"name": "a real one", "library": ["clascoterone"],
 "events": [{"drug": "clascoterone", "dose_mg": 50, "route": "topical", "repeat": 360, "every_hours": 12}]}
```
