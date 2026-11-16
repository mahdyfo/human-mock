# What it can do, and how good it is

## What the body holds today

- **Ten organ modules:** drug handling, pathogens, immunity, inflammation, throat
  tissue, temperature and vital signs, androgens, hair follicles, circulation, and
  whole-body effects.
- **Three conditions:** strep throat, a generic viral sore throat, and pattern hair
  loss, which lasts for years rather than days.
- **Seven molecular targets:** two enzymes that make DHT, the androgen receptor, a
  potassium channel, two prostaglandin receptors, and the salt receptor that
  spironolactone blocks. A compound changes how active a target is, and every organ
  that reads that target responds. One mechanism gives both a benefit and its side
  effects.
- **Reversible and irreversible binding.** A compound can hold a target down while it
  is present, or destroy it so the body has to make more. That is why finasteride
  suppresses DHT all day on a drug with a five-hour half-life.
- **Seven drugs in the body:** amoxicillin, penicillin V, ibuprofen, paracetamol,
  finasteride, dutasteride, and minoxidil.
- **Twelve more real compounds on a shelf,** to try before inventing anything:
  spironolactone, bicalutamide, flutamide, cyproterone acetate, clascoterone,
  diazoxide, pinacidil, cromakalim, latanoprost, bimatoprost, alfatradiol, and
  ketoconazole. Each one says whether it is approved, in trials, or research-only.
- **A check on what could be made.** An invented compound is measured against where
  real small molecules live, so a search cannot win by describing an impossible one.
- **Three routes:** by mouth, into a vein, and onto the scalp.
- **Experiments.** One call tries many treatments on the same virtual people, compares
  each with no treatment, and scores them against an objective you choose.
- **Settable physiology.** Any constant of the body can be changed for a session, to
  ask what would happen in a body that works differently.
- **Neural cells on every organ,** with memory neurons, a patient encoder, and an
  observation network. They start silent and learn from data.
- **Defaults fitted to real people.** Missing parameters are sampled from similar
  people in the NHANES health survey.
- **Session memory.** Continue, reset, rewind, fork, and review. Sessions survive a
  server restart.
- **A web page.** A body diagram and charts that update as time moves forward.

## How far it has got

- **The neural parts can learn.** Practice data comes from a body with hidden laws, such
  as older people clearing paracetamol more slowly. No equation says this, and the
  networks find it on people they never trained on. A test requires this on every
  training change.
- **It does not yet simulate a real body well.** It has 15 real training subjects and
  one family of illness with data. Its predictions moved toward published trial
  results, but got worse on one study it never saw.
  [TRAINING.md](TRAINING.md#what-to-expect) has the numbers.
- **Hair loss has no training data yet.** Its equations were set by hand so that
  finasteride and the untreated course land near published trial numbers. Everything
  else about it is an assumption. `humanmock evidence` lists each one.
- **A search can only recombine what is in the model.** It cannot find a mechanism
  nobody has put in. With seven targets it rediscovers known ideas, such as blocking
  the androgen receptor on the scalp and sparing the rest of the body.
- **It does not know any chemistry.** It never sees a molecule. You give it the numbers
  that say what a molecule does, and it works out what follows. Going from a structure
  to those numbers is a different problem that this project does not touch.
- **The library's numbers need checking.** The molecular weights come from the formulas
  and are safe. The potencies were written from memory of the literature and are marked
  "not re-verified", which makes checking them the most useful job in the project.
- **Nobody can die in it.** It has no severe poisoning or death, so even a dangerous
  overdose ends in recovery. Never read a result as proof that something is safe.

Getting further needs more data and more organs, which is why
[contributions](../CONTRIBUTING.md) matter.

## Evidence used so far

- [NHANES 2017-2018](https://wwwn.cdc.gov/nchs/nhanes/) for population values.
- [PK-DB](https://pk-db.com) for paracetamol concentration curves.
- [DailyMed amoxicillin label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=e82de7ec-0ca3-4afb-aa09-5ec5e7895b9d) for amoxicillin kinetics.
- [Cochrane review of antibiotics for sore throat, 2021](https://www.cochrane.org/evidence/CD000023_antibiotics-adults-and-children-sore-throats) for recovery rates.
- [Review of time to negative throat culture](https://pmc.ncbi.nlm.nih.gov/articles/PMC10103550/) for bacterial clearance.
- [EUCAST S. pyogenes calibration data](https://www.eucast.org/fileadmin/eucast/pdf/disk_criteria/validation_2026/S._pyogenes_v_10.0_January_2026.pdf) for penicillin susceptibility.

Every constant is listed with its source in
`src/humanmock/knowledge_data/physiology.yaml`, and every real compound in
`src/humanmock/knowledge_data/library.yaml`.
