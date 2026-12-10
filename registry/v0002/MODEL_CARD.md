# Model card: stationwatch v0002

Created 2026-12-10T16:21:40+00:00 from Git commit `777a5e892335a94b88c84b10d66913a482837db1`.

## Intended use

Gives the operations team at Lakeshore Bike Share the chance that a station runs out of bikes in the next hour, so a van can be sent early. The app raises a warning when the chance is 0.4 or more. It is a prompt for a dispatcher to look, not an automatic dispatch decision. It is trained on invented data and is for coursework only.

## Model

Logistic regression on standardised features (C = 0.01).
Seed 42. Warning threshold 0.4.
Chosen by the sweep (run_01): 2 candidates tied (seed ranges overlap); chose the simpler model.

## Data

Source: bike_data.make_station_hours() with default arguments. 6000 station-hours, 25.1% labelled as running empty.
Stratified split with seed 42: 3600 training, 1200 validation, 1200 test rows.
Training rows fingerprint (SHA-256): `556070d848212e2da87976755ae989b18e4d6225089e7308218867871cb8434c`.

## Results

Chosen on average_precision on the validation rows. Counts use the warning threshold 0.4.

| Measure | Baseline (validation) | This model (validation) | This model (test) |
|---|---|---|---|
| Average precision (chosen on) | 0.252 | 0.763 | 0.799 |
| ROC AUC | 0.500 | 0.894 | 0.914 |
| Recall (empty stations caught) | 0.000 | 0.669 | 0.656 |
| Precision (warnings that were right) | 0.000 | 0.687 | 0.710 |
| Accuracy | 0.748 | 0.840 | 0.846 |
| Empty stations missed | 302 | 100 | 104 |
| False alarms | 0 | 92 | 81 |

The baseline always answers 'will not run empty'. Its accuracy looks fine but it catches no empty stations.

Same settings repeated on seeds [42, 7, 2026]: validation average_precision mean 0.766, range 0.752 to 0.784.

The 1200 test rows were scored once, for this chosen model only, after the choice was made on validation rows.

Where it does worst: on the test rows it missed 104 of 302 stations that ran empty, and raised 81 false alarms.
The weakest group is '5 or more bikes now': it caught 78 of 180 empty stations (recall 0.43).

| Group (test rows) | Rows | Ran empty | Caught | Recall |
|---|---|---|---|---|
| rush hour (weekday 7-9, 16-18) | 277 | 98 | 52 | 0.531 |
| outside rush hour | 923 | 204 | 146 | 0.716 |
| event nearby | 85 | 30 | 23 | 0.767 |
| no event | 1115 | 272 | 175 | 0.643 |
| raining (rain_mm > 0) | 325 | 92 | 54 | 0.587 |
| dry | 875 | 210 | 144 | 0.686 |
| 5 or more bikes now | 1047 | 180 | 78 | 0.433 |
| fewer than 5 bikes now | 153 | 122 | 120 | 0.984 |

## Limits

- It has not seen real stations. Every row is invented by `bike_data.py`, so the numbers say nothing about real Lakeshore stations.
- It has not seen hours before 5:00 or after 22:00, stations with other capacities than 15, 19, 23, 27 or 35 docks, or weather outside the training range.
- It has not seen holidays, station closures, broken docks, neighbouring stations, or a van already on its way.
- Each row is treated on its own. It does not know about the hour before or the station's history, and the data has no time order, so it was not tested on future weeks.
- The threshold was set, not tuned for cost. Missing an empty station and sending a van for nothing have different costs that were not measured.
- The model file is a pickle. Only load files this project saved, with the hash check.
