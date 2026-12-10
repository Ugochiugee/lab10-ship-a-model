"""Gradio app. Serves the version named by MODEL_ROOT and MODEL_VERSION.

python -m stationwatch.serve
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd

from bike_data import FEATURES

from . import registry

# Allowed ranges for each input: (low, high, whole number?)
LIMITS: dict[str, tuple[float, float, bool]] = {
    "hour": (5, 22, True),
    "weekday": (0, 6, True),
    "temp_c": (-30, 45, False),
    "rain_mm": (0, 50, False),
    "capacity": (1, 60, True),
    "bikes_now": (0, 60, True),
    "event_nearby": (0, 1, True),
    "minutes_since_restock": (0, 1440, True),
}


class InputError(ValueError):
    pass


def check_inputs(raw: dict[str, Any]) -> dict[str, float]:
    """Return clean inputs, or raise InputError with one clear message."""
    clean, problems = {}, []
    for name in FEATURES:
        value = raw.get(name)
        low, high, whole = LIMITS[name]
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"{name} is missing")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            problems.append(f"{name} must be a number, got {value!r}")
            continue
        if number != number:  # NaN
            problems.append(f"{name} is missing")
            continue
        if whole and not number.is_integer():
            problems.append(f"{name} must be a whole number, got {value}")
            continue
        if not low <= number <= high:
            problems.append(f"{name} must be between {low} and {high}, got {value}")
            continue
        clean[name] = int(number) if whole else number
    if not problems and clean["bikes_now"] > clean["capacity"]:
        problems.append(
            f"bikes_now ({clean['bikes_now']}) cannot be more than "
            f"capacity ({clean['capacity']})"
        )
    if problems:
        raise InputError("Please fix the input: " + "; ".join(problems) + ".")
    return clean


def predict_proba(model, raw: dict[str, Any]) -> float:
    clean = check_inputs(raw)
    row = pd.DataFrame([clean], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


def describe(probability: float, threshold: float) -> str:
    verdict = (
        "WARNING: likely to run empty, consider sending a van."
        if probability >= threshold
        else "No warning."
    )
    return (
        f"Chance of running empty in the next hour: {probability:.2f} "
        f"(warning at {threshold}). {verdict}"
    )


def make_predict_fn(model, threshold: float):
    def predict(*values):
        try:
            p = predict_proba(model, dict(zip(FEATURES, values, strict=True)))
        except InputError as err:
            return str(err)
        return describe(p, threshold)

    return predict


def build_app(model, meta: dict[str, Any]):
    import gradio as gr

    defaults = {
        "hour": 8,
        "weekday": 1,
        "temp_c": 18.0,
        "rain_mm": 0.0,
        "capacity": 23,
        "bikes_now": 3,
        "event_nearby": 0,
        "minutes_since_restock": 400,
    }
    inputs = [
        gr.Number(label=f"{n} ({LIMITS[n][0]} to {LIMITS[n][1]})", value=defaults[n])
        for n in FEATURES
    ]
    return gr.Interface(
        fn=make_predict_fn(model, meta["settings"]["threshold"]),
        inputs=inputs,
        outputs=gr.Textbox(label="Result"),
        title=f"StationWatch {meta['version']}: will this station run out of bikes?",
        description="Invented data, coursework only. See the model card.",
        flagging_mode="never",
    )


def load_from_env(env=None):
    env = os.environ if env is None else env
    root = env.get("MODEL_ROOT", "registry")
    version = env.get("MODEL_VERSION", "latest")
    model, meta = registry.load_version(root, version)
    return model, meta, root


def main() -> int:
    try:
        model, meta, root = load_from_env()
    except (registry.VersionNotFoundError, registry.IntegrityError) as err:
        print(f"StationWatch cannot start: {err}", file=sys.stderr)
        return 1
    port = int(os.environ.get("PORT", "7860"))
    print(
        f"StationWatch serving model {meta['version']} from {root} "
        f"on http://127.0.0.1:{port}",
        flush=True,
    )
    build_app(model, meta).launch(server_name="127.0.0.1", server_port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
