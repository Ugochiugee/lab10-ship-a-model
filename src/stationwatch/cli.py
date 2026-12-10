"""Command line: run the sweep, or train and save one model.

python -m stationwatch.cli sweep --config configs/base.yaml --sweep configs/sweep.yaml
python -m stationwatch.cli train --config configs/forest.yaml --register
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from . import card, data, registry, train
from .config import Config, ConfigError, load_config, parse_overrides, with_settings
from .tracking import RunLog, git_commit

METRIC = train.SELECTION_METRIC
# If candidates are tied, prefer the simpler model: fewer parts, easier to explain.
SIMPLICITY_ORDER = {"logreg": 0, "forest": 1}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _data_info(df, split: data.Split, fp: str) -> dict[str, Any]:
    return {
        "source": "bike_data.make_station_hours() with default arguments",
        "n_total": int(len(df)),
        "positive_rate": round(float(df["runs_empty"].mean()), 4),
        "n_train": int(len(split.y_train)),
        "n_val": int(len(split.y_val)),
        "n_test": int(len(split.y_test)),
        "fingerprint": fp,
    }


def fit_and_score(cfg: Config, split: data.Split):
    model = train.fit(train.build_model(cfg), split.X_train, split.y_train)
    return model, train.evaluate(model, split.X_val, split.y_val, cfg.threshold)


def baseline_scores(cfg: Config, split: data.Split) -> dict[str, Any]:
    base = train.fit(train.build_baseline(), split.X_train, split.y_train)
    return train.evaluate(base, split.X_val, split.y_val, cfg.threshold)


def run_sweep(cfg: Config, sweep_path: str, register: bool = False) -> dict:
    spec = yaml.safe_load(Path(sweep_path).read_text(encoding="utf-8"))
    runs_spec: list[dict] = spec["runs"]
    seeds: list[int] = spec["seeds"]
    if len(runs_spec) < 6 or len(seeds) < 3:
        raise ConfigError("The sweep needs at least 6 runs and 3 seeds")

    df = data.load_data()
    split = data.split_data(df, cfg.seed)
    fp = data.fingerprint(split.X_train, split.y_train)
    log = RunLog(cfg.runs_dir)
    commit = git_commit()
    reports = Path(cfg.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    # 1. Baseline on the same validation rows.
    base_val = baseline_scores(cfg, split)
    rows = [{"run_id": "baseline", "model_type": "baseline", "settings": "{}"}]
    rows[0].update({f"val_{k}": v for k, v in base_val.items()})
    log.log("baseline", {"model_type": "baseline"}, fp, base_val, commit)
    print(f"baseline   {METRIC}={base_val[METRIC]:.4f}")

    # 2. The sweep: validation metrics only.
    results = []
    for i, settings in enumerate(runs_spec, start=1):
        run_cfg = with_settings(cfg, settings, f"sweep file {sweep_path}")
        _, val = fit_and_score(run_cfg, split)
        run_id = f"run_{i:02d}"
        log.log(run_id, run_cfg.to_dict(), fp, val, commit)
        results.append({"run_id": run_id, "cfg": run_cfg, "val": val})
        row = {
            "run_id": run_id,
            "model_type": run_cfg.model_type,
            "settings": json.dumps(run_cfg.model_settings(), sort_keys=True),
        }
        row.update({f"val_{k}": v for k, v in val.items()})
        rows.append(row)
        print(f"{run_id}     {METRIC}={val[METRIC]:.4f}  {row['settings']}")

    with (reports / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # 3. Repeat the best settings of each kind of model on several seeds.
    candidates = []
    for kind in sorted({r["cfg"].model_type for r in results}):
        best = max(
            (r for r in results if r["cfg"].model_type == kind),
            key=lambda r: r["val"][METRIC],
        )
        scores = []
        for s in seeds:
            seed_cfg = with_settings(best["cfg"], {"seed": s}, "seed repeat")
            seed_split = data.split_data(df, s)
            seed_fp = data.fingerprint(seed_split.X_train, seed_split.y_train)
            _, val = fit_and_score(seed_cfg, seed_split)
            log.log(
                f"{best['run_id']}_seed{s}", seed_cfg.to_dict(), seed_fp, val, commit
            )
            scores.append(val[METRIC])
        candidates.append(
            {
                "run_id": best["run_id"],
                "model_type": kind,
                "settings": best["cfg"].model_settings(),
                "seeds": seeds,
                "scores": scores,
                "mean": round(statistics.mean(scores), 4),
                "min": round(min(scores), 4),
                "max": round(max(scores), 4),
                "cfg": best["cfg"],
            }
        )

    # 4. Choose on validation. Tied = seed ranges overlap with the top mean's.
    top = max(candidates, key=lambda c: c["mean"])
    tied = [c for c in candidates if c["max"] >= top["min"] and c["min"] <= top["max"]]
    chosen = min(tied, key=lambda c: (SIMPLICITY_ORDER[c["model_type"]], -c["mean"]))
    reason = (
        f"{len(tied)} candidates tied (seed ranges overlap); chose the simpler model"
        if len(tied) > 1
        else "highest mean validation score, not tied"
    )
    print(f"chosen: {chosen['run_id']} ({chosen['model_type']}) because {reason}")

    # 5. Score the test rows once, for the chosen model only.
    chosen_cfg: Config = chosen["cfg"]
    model, val = fit_and_score(chosen_cfg, split)
    test = train.evaluate(model, split.X_test, split.y_test, chosen_cfg.threshold)
    groups = train.recall_by_group(
        model, split.X_test, split.y_test, chosen_cfg.threshold
    )
    seed_repeats = {k: chosen[k] for k in ("seeds", "scores", "mean", "min", "max")}
    final = {
        "selection_metric": METRIC,
        "chosen_run": chosen["run_id"],
        "chosen_settings": chosen_cfg.to_dict(),
        "reason": reason,
        "candidates": [{k: v for k, v in c.items() if k != "cfg"} for c in candidates],
        "tied_with": [c["run_id"] for c in tied if c is not chosen],
        "data_fingerprint": fp,
        "baseline_val": base_val,
        "val": val,
        "seed_repeats": seed_repeats,
        "test_scored_once": True,
        "test": test,
        "recall_by_group_test": groups,
    }
    _write_json(reports / "final.json", final)
    print(f"test       {METRIC}={test[METRIC]:.4f}  (scored once)")

    if register:
        meta = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "settings": chosen_cfg.to_dict(),
            "data": _data_info(df, split, fp),
            "selection_metric": METRIC,
            "baseline_val": base_val,
            "val": val,
            "seed_repeats": seed_repeats,
            "test": test,
            "test_scored_once": True,
            "recall_by_group": groups,
            "chosen": True,
            "note": f"Chosen by the sweep ({chosen['run_id']}): {reason}.",
        }
        version = registry.save_version(
            model, meta, chosen_cfg.registry_dir, card.render_card
        )
        print(f"saved {chosen_cfg.registry_dir}/{version}")
    return final


def run_train(cfg: Config, register: bool = False) -> dict:
    """Train one model from the config. Validation only; the test rows stay unseen."""
    df = data.load_data()
    split = data.split_data(df, cfg.seed)
    fp = data.fingerprint(split.X_train, split.y_train)
    commit = git_commit()
    model, val = fit_and_score(cfg, split)
    base_val = baseline_scores(cfg, split)
    RunLog(cfg.runs_dir).log("train", cfg.to_dict(), fp, val, commit)
    print(f"{cfg.model_type}  {METRIC}={val[METRIC]:.4f}  baseline={base_val[METRIC]}")
    if register:
        meta = {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "settings": cfg.to_dict(),
            "data": _data_info(df, split, fp),
            "selection_metric": METRIC,
            "baseline_val": base_val,
            "val": val,
            "test": None,
            "test_scored_once": False,
            "chosen": False,
            "note": "Trained from a single config, before the sweep. Not the chosen "
            "model.",
        }
        version = registry.save_version(model, meta, cfg.registry_dir, card.render_card)
        print(f"saved {cfg.registry_dir}/{version}")
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stationwatch")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sweep", "train"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        p.add_argument("--set", action="append", metavar="NAME=VALUE", default=[])
        p.add_argument("--register", action="store_true", help="save a version")
        if name == "sweep":
            p.add_argument("--sweep", default="configs/sweep.yaml")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=parse_overrides(args.set))
    except ConfigError as err:
        print(f"Configuration error: {err}", file=sys.stderr)
        return 2
    if args.command == "sweep":
        run_sweep(cfg, args.sweep, register=args.register)
    else:
        run_train(cfg, register=args.register)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
