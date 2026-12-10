"""Write MODEL_CARD.md from a version's saved metadata. No numbers typed by hand."""

from __future__ import annotations

from typing import Any

REQUIRED_HEADINGS = ("Intended use", "Model", "Data", "Results", "Limits")

_ROWS = [
    ("average_precision", "Average precision (chosen on)"),
    ("roc_auc", "ROC AUC"),
    ("recall", "Recall (empty stations caught)"),
    ("precision", "Precision (warnings that were right)"),
    ("accuracy", "Accuracy"),
    ("missed_empty", "Empty stations missed"),
    ("false_alarms", "False alarms"),
]


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _model_line(settings: dict[str, Any]) -> str:
    if settings["model_type"] == "logreg":
        return (
            "Logistic regression on standardised features "
            f"(C = {settings['logreg_c']})."
        )
    return (
        f"Random forest with {settings['forest_n_estimators']} trees, "
        f"max depth {settings['forest_max_depth']}, "
        f"min samples per leaf {settings['forest_min_samples_leaf']}."
    )


def render_card(meta: dict[str, Any]) -> str:
    s = meta["settings"]
    data = meta["data"]
    base = meta["baseline_val"]
    val = meta["val"]
    test = meta.get("test")
    thr = s["threshold"]
    lines = [
        f"# Model card: stationwatch {meta['version']}",
        "",
        f"Created {meta['created_at']} from Git commit `{meta['git_commit']}`.",
        "",
        "## Intended use",
        "",
        "Gives the operations team at Lakeshore Bike Share the chance that a "
        "station runs out of bikes in the next hour, so a van can be sent early. "
        f"The app raises a warning when the chance is {thr} or more. It is a "
        "prompt for a dispatcher to look, not an automatic dispatch decision. "
        "It is trained on invented data and is for coursework only.",
        "",
        "## Model",
        "",
        _model_line(s),
        f"Seed {s['seed']}. Warning threshold {thr}.",
        f"{meta.get('note', '')}",
        "",
        "## Data",
        "",
        f"Source: {data['source']}. {data['n_total']} station-hours, "
        f"{data['positive_rate']:.1%} labelled as running empty.",
        f"Stratified split with seed {s['seed']}: {data['n_train']} training, "
        f"{data['n_val']} validation, {data['n_test']} test rows.",
        f"Training rows fingerprint (SHA-256): `{data['fingerprint']}`.",
        "",
        "## Results",
        "",
        f"Chosen on {meta['selection_metric']} on the validation rows. "
        f"Counts use the warning threshold {thr}.",
        "",
        "| Measure | Baseline (validation) | This model (validation) |"
        + (" This model (test) |" if test else ""),
        "|---|---|---|" + ("---|" if test else ""),
    ]
    for key, label in _ROWS:
        row = f"| {label} | {_fmt(base.get(key))} | {_fmt(val.get(key))} |"
        if test:
            row += f" {_fmt(test.get(key))} |"
        lines.append(row)
    lines.append("")
    lines.append(
        "The baseline always answers 'will not run empty'. Its accuracy looks "
        "fine but it catches no empty stations."
    )
    lines.append("")

    rep = meta.get("seed_repeats")
    if rep:
        lines.append(
            f"Same settings repeated on seeds {rep['seeds']}: validation "
            f"{meta['selection_metric']} mean {rep['mean']:.3f}, "
            f"range {rep['min']:.3f} to {rep['max']:.3f}."
        )
        lines.append("")

    if test:
        lines.append(
            f"The {test['n_rows']} test rows were scored once, for this chosen "
            "model only, after the choice was made on validation rows."
        )
        lines.append("")
        lines.append(
            f"Where it does worst: on the test rows it missed "
            f"{test['missed_empty']} of {test['n_empty']} stations that ran empty, "
            f"and raised {test['false_alarms']} false alarms."
        )
        groups = meta.get("recall_by_group") or {}
        scored = [(k, v) for k, v in groups.items() if v["recall"] is not None]
        if scored:
            worst = min(scored, key=lambda kv: kv[1]["recall"])
            lines.append(
                f"The weakest group is '{worst[0]}': it caught "
                f"{worst[1]['caught']} of {worst[1]['empty']} empty stations "
                f"(recall {worst[1]['recall']:.2f})."
            )
            lines.append("")
            lines.append("| Group (test rows) | Rows | Ran empty | Caught | Recall |")
            lines.append("|---|---|---|---|---|")
            for name, g in groups.items():
                lines.append(
                    f"| {name} | {g['rows']} | {g['empty']} | {g['caught']} | "
                    f"{_fmt(g['recall'])} |"
                )
    else:
        lines.append(
            "The test rows were not scored for this version. It was not the "
            "chosen model, and the test rows are kept for the chosen model only."
        )
        lines.append("")
        lines.append(
            f"Where it does worst: on the validation rows it missed "
            f"{val['missed_empty']} of {val['n_empty']} stations that ran empty, "
            f"and raised {val['false_alarms']} false alarms."
        )
    lines += [
        "",
        "## Limits",
        "",
        "- It has not seen real stations. Every row is invented by "
        "`bike_data.py`, so the numbers say nothing about real Lakeshore stations.",
        "- It has not seen hours before 5:00 or after 22:00, stations with other "
        "capacities than 15, 19, 23, 27 or 35 docks, or weather outside the "
        "training range.",
        "- It has not seen holidays, station closures, broken docks, "
        "neighbouring stations, or a van already on its way.",
        "- Each row is treated on its own. It does not know about the hour "
        "before or the station's history, and the data has no time order, so it "
        "was not tested on future weeks.",
        "- The threshold was set, not tuned for cost. Missing an empty station "
        "and sending a van for nothing have different costs that were not "
        "measured.",
        "- The model file is a pickle. Only load files this project saved, with "
        "the hash check.",
        "",
    ]
    return "\n".join(lines)
