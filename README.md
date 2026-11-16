# humanmock

[![tests](https://github.com/mahdyfo/human-mock/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdyfo/human-mock/actions/workflows/tests.yml)

**A virtual human body you can run experiments on.**

Describe a person, give them an illness or a medicine, and move time forward. The body
responds hour by hour: drug levels rise and fall, bacteria die off, a fever breaks, hair
thins or grows back. It runs on a crowd of similar virtual people at once, so you see a
range of outcomes rather than a single guess.

> **For research, not medicine.** Do not use it to diagnose or treat anyone. It covers a
> small part of the body, most of its numbers are still assumptions, and a good result
> in it is an idea to test in a laboratory, never proof.

## Try it

You need [Python 3.11 or newer](https://www.python.org/downloads/). Download this
project ([zip](https://github.com/mahdyfo/human-mock/archive/refs/heads/main.zip)) or
clone it, then:

- **Windows:** double-click `start.bat`
- **macOS or Linux:** run `./start.sh`

The first start sets itself up, which takes a few minutes. Then a page opens in your
browser. Everything stays on your computer.

On the page:

1. Press **Try an example** to get a patient who is ill.
2. Give them a medicine.
3. Move time forward and watch the charts and the body diagram change.

Click any point on a chart to go back to that moment, or to try something else from
there and compare the two paths.

## What you can do with it

- **Watch a treatment play out.** Strep throat on amoxicillin, a fever on paracetamol,
  or years of hair loss on finasteride.
- **Compare treatments fairly.** Run many side by side on copies of the same virtual
  people, so they differ only by their treatment.
- **Invent a drug.** Describe what it does to the body's molecular targets, see what
  follows, side effects included, and ask whether a real molecule could be like that.
- **Change the body.** Set any physiological constant and ask what would happen.
- **Drive it from code.** Everything on the page is also an HTTP API that remembers
  each session, so a script or an AI agent can run the experiments.

## Use it from code

Set it up from the command line:

```powershell
git clone https://github.com/mahdyfo/human-mock
cd human-mock
python -m venv .venv
.venv\Scripts\Activate.ps1       # macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
humanmock serve                  # the API on http://127.0.0.1:8000
```

Then, from Python:

```python
import httpx

api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=600)

# A 30-year-old with strep throat, as a crowd of 64 similar virtual people.
session = api.post("/v1/sessions", json={
    "patient": {"age_years": 30, "sex": "male"},
    "conditions": [{"name": "strep_a"}],
    "people": 64,
}).json()

# Amoxicillin three times a day for ten days.
result = api.post(f"/v1/sessions/{session['session_id']}/step", json={
    "duration": "10d",
    "events": [{"drug": "amoxicillin", "dose_mg": 500, "repeat": 30, "every_hours": 8}],
}).json()

print(result["observations"]["throat_pain_0_10"])  # {'p10': 0.02, 'p50': 0.09, 'p90': 0.43}
print(result["share_of_people"]["sore_throat"])     # 0.0
```

The session remembers the body, so the next step carries on from day ten. Interactive
documentation is at http://127.0.0.1:8000/docs, and [docs/API.md](docs/API.md) covers
the rest.

## How it works

Each organ is a short Python file of equations that physiologists already trust. Beside
each organ sits a small neural network that starts silent and learns, from real patient
data, what the equations miss. Drugs act on molecular targets, and every organ that
reads a target responds, so a drug's benefit and its side effects come from the same
mechanism. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the details.

## How good is it?

It is an early starting point. It models ten organ systems, three conditions (strep
throat, a viral sore throat, and pattern hair loss), seven drugs, and twelve more real
compounds to try. It has been trained on only 15 real people, the hair loss part has no
training data at all, and nobody can die in it, so never read a result as proof that
something is safe. [docs/STATUS.md](docs/STATUS.md) lists everything it holds, how far
it has got, and where its numbers come from.

## Where to go next

| I want to | Read |
|---|---|
| Call the API | [docs/API.md](docs/API.md) |
| Search for a new treatment | [examples/search_for_a_treatment/](examples/search_for_a_treatment/) |
| Understand how it works | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Train it on data | [docs/TRAINING.md](docs/TRAINING.md) |
| See what it holds and how good it is | [docs/STATUS.md](docs/STATUS.md) |
| Help build it | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Help build it

Most contributions need no machine learning. One number from a paper, with its
citation, is a real help. Run `humanmock evidence` to list every value still waiting
for a source. [CONTRIBUTING.md](CONTRIBUTING.md) shows how to add a drug, an illness,
data, or a whole organ, step by step.

## Licence

The code is released under the [MIT licence](LICENSE). Downloaded datasets keep their
own licences, which is why they are not stored in this repository.
