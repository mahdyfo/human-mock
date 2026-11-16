# How the simulator is built

## The idea

A neural network that learns a whole body from data would need far more data than
exists, and it would produce confident nonsense outside what it had seen. So this
body combines equations people already trust with neural networks that learn what
those equations miss.

## One virtual person

A person is a single vector that changes over time according to one differential
equation. It has two parts.

**Physiological states** are named things: drug levels, bacterial load, immune
activation, cytokines, tissue damage, temperature.

**Memory neurons** are unnamed. Each organ owns four leaky integrators, with time
constants starting at 6 hours, 1 day, 1 week, and 2 months. They can hold on to
things the equations have no variable for. Training can adjust their time constants.

The rate of change of each physiological state is:

```
known biology from the organ module + bounded neural correction
```

## Targets

A drug acts in two ways. Direct effects, such as killing bacteria, are fields of the
drug. Everything else goes through molecular targets, which are listed under
`targets:` in `physiology.yaml`.

Only unbound drug engages a target, and a potency is stated against that free level in
nanomolar. This matters: it makes a number in the model the same kind of number a
laboratory measures, so the two can be compared.

A compound changes how active a target is, where 1 is that person's usual level. Each
organ reads the targets it depends on. The potassium channel is read by hair
follicles, which grow better when it opens, and by blood vessels, which relax and
lower blood pressure. So a compound that opens it gets both, without anyone writing a
side effect for that compound.

This is also what makes a search possible. A compound is a short list of numbers: how
the body handles it, and an effect and a potency on each target.

### Holding a target down, or destroying it

Reversible binding follows the free drug level from moment to moment and stops when the
drug is cleared. Irreversible binding destroys the target, and the body has to make a
new one over days.

The difference is not a detail. Finasteride has a half-life of about five hours, yet one
daily dose suppresses DHT around the clock. A reversible inhibitor would need a potency
far beyond anything achievable to do that. So the share of each target still working is
a state of the body, in `organs/targets.py`, and an irreversible compound supplies a
rate of destruction through `k_inact` rather than an instant effect. Each target
declares its own `recovery_h`.

One consequence is worth knowing: because recovery is slow, even a weak off-target
destruction rate accumulates. Finasteride acts on the type 1 enzyme about seven hundred
times more weakly than on type 2, and that still shows up.

Scalp skin has its own level of each drug. A dose put on the scalp raises that level
far more than the blood level, so an organ in the scalp can respond while the rest of
the body barely does.

## Lasting conditions

An infection starts from an exposure and runs for days. A lasting condition, listed
under `conditions:` in `physiology.yaml`, is a body that works differently. It
multiplies system constants and sets where some states start, each by severity. Pattern
hair loss raises how strongly androgens shrink follicles and starts with some follicles
already lost.

A caller can change the same constants directly with `physiology` when creating a
session. Both arrive as a per-person multiplier on top of the usual value.

## The networks

| Network | Input | Output |
|---|---|---|
| Patient encoder | Age, weight, labs, and other parameters | A personal embedding, and personal adjustments to constants and drug clearance |
| Organ cell, one per organ | That organ's states and memory neurons, connected organs' states, and the embedding | A correction per state, and a drive for each memory neuron |
| Observation network | The whole state and the embedding | A correction to each measurement |

Organs only see the organs they are physiologically connected to, which limits how
much the networks can invent.

## Why learning cannot break the body

- **Silent start.** The last layer of every network starts at zero, so an untrained
  body is exactly the equations.
- **Bounded corrections.** Each state declares the largest correction per hour.
- **Physical gates.** A drug correction is proportional to the drug present, so no
  drug appears from nothing. A pathogen at extinction stays extinct.
- **Prior pull.** Training penalises moving physiological constants far from their
  starting values.

## Three kinds of memory

| Memory | Where it lives | What it does |
|---|---|---|
| Session memory | SQLite snapshots on disk | Resume, reset, fork, and review, even after a restart |
| Biological memory | The immune memory state | A second infection is milder, because the body remembers |
| Neural memory | The memory neurons | Trained slow effects with no named variable |

All three are saved in each snapshot. A reset restores all three, so a body really
forgets what happened after the step it returns to.

## Uncertainty

A session holds a cloud of virtual people rather than one person. Parameters the
caller left out are sampled from similar people in NHANES, and each person gets their
own physiological variation. Results are reported as the 10th, 50th, and 90th
percentiles across that cloud. An ensemble of trained models spreads people across
models, so disagreement between models widens the results too.

Every response also says whether the request stays within what the model was trained
on. An AI agent searching for treatments should treat results outside that support
as unreliable, because an optimiser is naturally drawn to wherever a model is wrong.

## Keeping gradients meaningful

Training sends gradients backward through the solver, and this can fail without any
visible sign in the results. The adaptive solver chooses its steps by the errors it
sees. A fast state sitting at zero, such as a drug nobody has taken, shows no error, so
the solver may step too far for it. Going forward nothing goes wrong. Going backward,
that state's gradient grows on every step until it drowns every real signal or overflows.

Three things prevent this, and none of them changes a forward result:

- **The largest training step is 1 hour,** inside the stability limit of the fastest
  states. At 2 hours, gradients reach hundreds of millions. At 1 hour they are about 5,
  and they match the values at 30 minutes.
- **Amounts too small for the solver to resolve pass no gradient,** because below its
  tolerance the value is numerical noise.
- **A cap keeps every gradient through the solver finite,** as a safety net.

Training counts any step it has to skip, and a test in `tests/test_contract.py` fails
for any organ that makes gradients explode.

## Experiments

An experiment copies one cloud of virtual people once per arm and runs all the copies
together. Each arm has its own drug table, so every arm can hold different hypothetical
compounds. Person 3 in one arm is the same body as person 3 in every other arm, which
lets a score compare each person with themselves in the control arm.

## Time

Doses and exposures are instant jumps applied at segment boundaries. Between them,
the differential equation is solved with an adaptive method. This makes advancing
8 hours once match advancing 1 hour eight times, and a test enforces that.

The solver takes steps of at most one hour, so a year for 64 people takes about 15
seconds. A long quiet stretch is split into pieces to stay inside the solver's step limit.

## Files

| Path | Purpose |
|---|---|
| `src/humanmock/organs/` | The biology, one file per organ |
| `src/humanmock/knowledge_data/physiology.yaml` | Patient parameters, constants, illnesses, and drugs, with sources |
| `examples/add_an_organ/` | A complete worked example of adding an organ |
| `src/humanmock/model.py` | Assembles organs and networks into one equation |
| `src/humanmock/population.py` | Fills in missing parameters |
| `src/humanmock/engine.py` | Runs virtual people through time |
| `src/humanmock/sessions.py` | Session memory |
| `src/humanmock/api.py` | The HTTP API |
| `src/humanmock/ui/` | The web page, in plain HTML, CSS, and JavaScript |
| `src/humanmock/data/` | Downloads and converters |
| `src/humanmock/training/train.py` | The training loop |
| `scripts/behaviour_report.py` | Standard scenarios against known targets |
| `tests/test_contract.py` | Rules every organ and constant must follow, applied automatically |
| `tests/test_contributor_guide.py` | Follows the contributor guide, so it cannot go out of date |

## How contributions plug in

Everything outside `organs/` and `physiology.yaml` reads their declarations, so biology
can grow without changing the rest of the code.

| Declared in | Reaches |
|---|---|
| `StateDef` in an organ | The solver, a neural cell, the physics gates, `include_internal`, and the page |
| `Measurement` in an organ | The observation network, data files, training, API responses, charts, and the body diagram |
| `Share` in an organ | Trial outcomes in data files, `share_of_people` in responses, and chart thresholds |
| `patient:` in the YAML | The API, data files, missing value sampling, and the patient encoder |
| `drugs:` in the YAML | The API, data files, and the number of drug slots |
| `targets:` in the YAML | Three numbers per drug, the API, the design space, and the page |
| `conditions:` in the YAML | The API, the design space, and the page |
| `pathogens:` in the YAML | The API, data files, and every per-pathogen state |

Each of these changes the shape of the body, so a trained model records the shape it
was trained on and refuses to load into a different one.
