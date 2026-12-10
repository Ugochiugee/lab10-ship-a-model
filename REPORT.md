# Hand-over note: stationwatch v0002

**What it is.** A logistic regression model that gives the chance a station runs out of
bikes in the next hour. We ship **v0002**. Start it from the repository root with:

```powershell
$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve
```

**How I chose it.** I chose on average precision on the 1,200 validation rows. About one
station-hour in four runs empty, so a model that always says "no" is 75% accurate and
finds nothing. Average precision only rewards ranking the real empty stations first. The
most-common-label baseline scored 0.252. I tried three logistic regressions and three
random forests. The best of each kind was repeated on three seeds: logistic regression
(C = 0.01) averaged 0.767 (range 0.752 to 0.784), the random forest (200 trees, depth 8)
averaged 0.755 (range 0.742 to 0.778). The ranges overlap, so I cannot say which is
better. The three logistic regressions were also tied (within 0.002). I broke the tie by
taking the simpler model: it is smaller, faster and easier to explain.

**What it scores.** On the test rows, scored once after the choice: average precision
0.799, recall 0.66, precision 0.71 at the 0.4 warning threshold. Accuracy is 0.846, but
accuracy alone hides that the model still **missed 104 of the 302 stations that ran
empty** (and the baseline missed all 302 with 0.75 accuracy). It also sent 81 false
alarms. The test score is a little above the validation range, which is chance from one
split, so plan on about 0.75 to 0.78.

**How to trace and repeat it.** `registry/v0002/metadata.json` holds the settings, the
training-data fingerprint, the Git commit, the library versions and the model file hash.
Every run is logged in `runs/runs.jsonl`. To recreate `reports/`:

```powershell
python -m stationwatch.cli sweep --config configs/base.yaml --sweep configs/sweep.yaml
```

**Where it fails and what I did not test.**

- It is weakest when a station still shows 5 or more bikes: it caught only 78 of 180 of
  those that ran empty. A station that looks fine can still drain, so do not ignore busy
  stations with no warning.
- It caught 52 of 98 empties during weekday rush hours. Rush hour needs a human check.
- It was trained on invented data only. It has not seen holidays, closures, broken docks,
  nearby stations or a van already on its way, and it was not tested on future weeks.
- The 0.4 threshold was not tuned to what a missed station or a wasted trip costs you.
  Lowering it catches more empties at the price of more false alarms.
