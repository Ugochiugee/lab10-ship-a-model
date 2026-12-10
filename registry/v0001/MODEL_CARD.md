# Model card: stationwatch v0001

Created 2026-12-10T16:21:37+00:00 from Git commit `777a5e892335a94b88c84b10d66913a482837db1`.

## Intended use

Gives the operations team at Lakeshore Bike Share the chance that a station runs out of bikes in the next hour, so a van can be sent early. The app raises a warning when the chance is 0.4 or more. It is a prompt for a dispatcher to look, not an automatic dispatch decision. It is trained on invented data and is for coursework only.

## Model

Logistic regression on standardised features (C = 1.0).
Seed 42. Warning threshold 0.4.
Trained from a single config, before the sweep. Not the chosen model.

## Data

Source: bike_data.make_station_hours() with default arguments. 6000 station-hours, 25.1% labelled as running empty.
Stratified split with seed 42: 3600 training, 1200 validation, 1200 test rows.
Training rows fingerprint (SHA-256): `556070d848212e2da87976755ae989b18e4d6225089e7308218867871cb8434c`.

## Results

Chosen on average_precision on the validation rows. Counts use the warning threshold 0.4.

| Measure | Baseline (validation) | This model (validation) |
|---|---|---|
| Average precision (chosen on) | 0.252 | 0.762 |
| ROC AUC | 0.500 | 0.893 |
| Recall (empty stations caught) | 0.000 | 0.692 |
| Precision (warnings that were right) | 0.000 | 0.674 |
| Accuracy | 0.748 | 0.838 |
| Empty stations missed | 302 | 93 |
| False alarms | 0 | 101 |

The baseline always answers 'will not run empty'. Its accuracy looks fine but it catches no empty stations.

The test rows were not scored for this version. It was not the chosen model, and the test rows are kept for the chosen model only.

Where it does worst: on the validation rows it missed 93 of 302 stations that ran empty, and raised 101 false alarms.

## Limits

- It has not seen real stations. Every row is invented by `bike_data.py`, so the numbers say nothing about real Lakeshore stations.
- It has not seen hours before 5:00 or after 22:00, stations with other capacities than 15, 19, 23, 27 or 35 docks, or weather outside the training range.
- It has not seen holidays, station closures, broken docks, neighbouring stations, or a van already on its way.
- Each row is treated on its own. It does not know about the hour before or the station's history, and the data has no time order, so it was not tested on future weeks.
- The threshold was set, not tuned for cost. Missing an empty station and sending a van for nothing have different costs that were not measured.
- The model file is a pickle. Only load files this project saved, with the hash check.
