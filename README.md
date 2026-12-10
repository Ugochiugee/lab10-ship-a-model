# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve` (PowerShell, from the repository root)

## What it does

Lakeshore Bike Share wants a warning one hour before a station runs out of bikes, so a
van can be sent early. stationwatch trains a model on 6,000 invented station-hour rows
from `bike_data.py`, tracks every run, saves models as numbered versions with a model
card, and serves the chosen version in a Gradio app. The app takes eight inputs and
returns the chance the station runs empty in the next hour, with a warning at 0.4 or
more.

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root, because `bike_data.py` sits there.

```powershell
conda env create -f environment.yml
conda activate lab10-ship-a-model

# the sweep: baseline + 6 runs, 3 seeds, test scored once; recreates reports/
python -m stationwatch.cli sweep --config configs/base.yaml --sweep configs/sweep.yaml

# train one model from a config (validation only)
python -m stationwatch.cli train --config configs/forest.yaml

# add --register to either command to save a new version in registry/

# the app
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve

# the checks
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Configuration (the order of precedence, and .env.example)

All settings live in one frozen `Config` dataclass (`src/stationwatch/config.py`) that is
checked when it is built. Settings are read in this order, weakest first:

1. defaults in the code
2. a YAML file (`configs/base.yaml` for logistic regression, `configs/forest.yaml` for
   the random forest)
3. `STATIONWATCH_*` environment variables, for example `STATIONWATCH_SEED=7`
4. command-line values, for example `--set threshold=0.3`

Settings: `seed`, `model_type` (`logreg` or `forest`), `logreg_c`,
`forest_n_estimators`, `forest_max_depth`, `forest_min_samples_leaf`, `threshold`,
`runs_dir`, `registry_dir`, `reports_dir`. A misspelled name (for example `thresold`)
or a bad value (for example `threshold=1.5`) stops the run with a clear message.

`.env.example` names the app settings (`MODEL_ROOT`, `MODEL_VERSION`, `PORT`) with no
secret values. Copy it to `.env` if needed. `.env` is ignored by Git. This project needs
no tokens or passwords.

## Data and split

`bike_data.make_station_hours()` with its default arguments: 6,000 rows, 1,509 (25.1%)
labelled 1 (ran empty). The rows are split once, before anything is fitted, into
stratified 60/20/20 parts with the seed from the Config: 3,600 training, 1,200
validation and 1,200 test rows. A SHA-256 fingerprint of the training rows is stored
with every run and every version. With seed 42 it is `556070d8...cb8434c`.

## Experiments (what you tried, how you chose, the seeds)

Measure: average precision (area under the precision-recall curve) on the validation
rows. About 1 row in 4 is a 1, so a model that always says "no" gets 75% accuracy and
finds no empty stations. Average precision only rewards putting the real empty stations
at the top.

| Run | Model | Settings | Validation average precision |
|---|---|---|---|
| baseline | most common label | always 0 | 0.252 |
| run_01 | logistic regression | C = 0.01 | 0.763 |
| run_02 | logistic regression | C = 0.1 | 0.762 |
| run_03 | logistic regression | C = 1.0 | 0.762 |
| run_04 | random forest | 100 trees, depth 4 | 0.723 |
| run_05 | random forest | 200 trees, depth 8, leaf 5 | 0.742 |
| run_06 | random forest | 300 trees, depth 12, leaf 2 | 0.730 |

The best settings of each kind were repeated on seeds 42, 7 and 2026 (new split and new
model each time):

| Candidate | Mean | Range |
|---|---|---|
| run_01 logistic regression | 0.767 | 0.752 to 0.784 |
| run_05 random forest | 0.755 | 0.742 to 0.778 |

The ranges overlap, so the two are effectively tied. The three logistic regression runs
are also tied (within 0.002). The tie was broken by choosing the simpler model, logistic
regression with C = 0.01. The test rows were then scored once, for that model only:
average precision 0.799. Every run is in `runs/runs.jsonl` (not committed), the table is
in `reports/results.csv`, and the choice and test scores are in `reports/final.json`.

## Versions (what each version is, and the pickle warning)

| Version | What it is |
|---|---|
| v0001 | Logistic regression, C = 1.0, from `configs/base.yaml`, trained before the sweep. Validation only, test rows not scored. |
| v0002 | The chosen model from the sweep: logistic regression, C = 0.01. Test rows scored once. **This is the version we ship.** |

Each version folder holds `model.joblib`, `metadata.json` (settings, metrics, data
fingerprint, Git commit, library versions and the SHA-256 of the model file) and
`MODEL_CARD.md`, written by `card.py` from the metadata. A save always creates the next
free folder and never overwrites. Loading checks the model file's hash first and refuses
a file that does not match.

**Pickle warning:** `model.joblib` is a pickle, and loading a pickle can run any code
inside it. Only load model files this project saved itself. Never load a `.joblib` file
from another person or the internet, even with a matching hash in a metadata file they
also sent you, because they could have written both.

## Running the app (environment variables, which version you ship)

The app reads `MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (default `latest`)
from the environment, and `PORT` (default 7860). We ship **v0002**. Always set
`MODEL_VERSION` explicitly: if a new version is saved and `MODEL_VERSION` is not
changed, the app keeps serving the old one and nothing says so. If the version does not
exist, the app does not start and prints the versions that do. Missing or out-of-range
inputs return a "Please fix the input" message. Evidence is in
`reports/app_check.txt`.

## Tests

`python -m pytest` runs 22 tests in about 2 seconds:

- `tests/test_config.py`: precedence file, then environment, then override
  (parametrized), bad and misspelled settings, frozen Config
- `tests/test_data_train.py`: split sizes and no overlap, identical metrics and
  fingerprint for the same seed and a new fingerprint for a new seed, the chosen model
  beats the baseline, the run log records runs and finds the best
- `tests/test_registry_card_app.py`: two saves give two versions without overwriting,
  load by name and as latest, a damaged model file is refused, the model card has the
  required headings and the baseline, the app returns a probability for good input and a
  clear message for missing or out-of-range input

The damaged-file test appends bytes to the pickle. joblib would still load that file, so
the test only passes because of the hash check.

## Limitations

- All data is invented. Nothing here says how real stations behave.
- On the test rows the model missed 104 of 302 stations that ran empty and raised 81
  false alarms. It is weakest when a station still has 5 or more bikes (caught 78 of 180)
  and during weekday rush hours (caught 52 of 98).
- It has not seen hours outside 5:00 to 22:00, other station sizes, holidays, closures,
  neighbouring stations or vans already on the way. The rows have no time order, so it
  was not tested on future weeks.
- The 0.4 threshold was set, not tuned to the cost of a missed station versus a wasted
  van trip.
- The test score (0.799) is a little above the top of the validation seed range (0.784).
  That is one split of 1,200 rows, so expect numbers nearer 0.75 to 0.78 in general.
