"""Settings for stationwatch.

Order of precedence, weakest first:
defaults in this file < YAML file < STATIONWATCH_* environment variables
< command-line overrides.
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")


class ConfigError(ValueError):
    """Raised when a setting is unknown or has an invalid value."""


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logreg"
    logreg_c: float = 1.0
    forest_n_estimators: int = 200
    forest_max_depth: int = 8
    forest_min_samples_leaf: int = 5
    threshold: float = 0.4
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self) -> None:
        problems = []
        if self.seed < 0:
            problems.append(f"seed must be 0 or more, got {self.seed}")
        if self.model_type not in MODEL_TYPES:
            problems.append(
                f"model_type must be one of {MODEL_TYPES}, got {self.model_type!r}"
            )
        if self.logreg_c <= 0:
            problems.append(f"logreg_c must be above 0, got {self.logreg_c}")
        if self.forest_n_estimators < 1:
            problems.append(
                f"forest_n_estimators must be 1 or more, got {self.forest_n_estimators}"
            )
        if self.forest_max_depth < 1:
            problems.append(
                f"forest_max_depth must be 1 or more, got {self.forest_max_depth}"
            )
        if self.forest_min_samples_leaf < 1:
            problems.append(
                "forest_min_samples_leaf must be 1 or more, "
                f"got {self.forest_min_samples_leaf}"
            )
        if not 0 < self.threshold < 1:
            problems.append(f"threshold must be between 0 and 1, got {self.threshold}")
        for name in ("runs_dir", "registry_dir", "reports_dir"):
            if not str(getattr(self, name)).strip():
                problems.append(f"{name} must not be empty")
        if problems:
            raise ConfigError("Invalid configuration: " + "; ".join(problems))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def model_settings(self) -> dict[str, Any]:
        """Only the settings that describe the model itself."""
        if self.model_type == "logreg":
            return {"model_type": "logreg", "logreg_c": self.logreg_c}
        return {
            "model_type": "forest",
            "forest_n_estimators": self.forest_n_estimators,
            "forest_max_depth": self.forest_max_depth,
            "forest_min_samples_leaf": self.forest_min_samples_leaf,
        }


_TYPES = {f.name: f.type for f in fields(Config)}


def _check_name(name: str, source: str) -> None:
    if name not in _TYPES:
        close = difflib.get_close_matches(name, list(_TYPES), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ConfigError(f"Unknown setting {name!r} in {source}.{hint}")


def _convert(name: str, value: Any, source: str) -> Any:
    kind = _TYPES[name]
    try:
        if kind == "int":
            if isinstance(value, bool) or (
                isinstance(value, float) and not value.is_integer()
            ):
                raise ValueError
            return int(value)
        if kind == "float":
            if isinstance(value, bool):
                raise ValueError
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Setting {name!r} from {source} must be {kind}, got {value!r}"
        ) from None


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must hold key: value pairs")
    return data


def load_config(
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Build one checked Config from defaults, file, environment and overrides."""
    env = os.environ if env is None else env
    values: dict[str, Any] = {}

    if path is not None:
        for name, value in read_yaml(path).items():
            _check_name(name, f"file {path}")
            values[name] = _convert(name, value, f"file {path}")

    for key, value in env.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX) :].lower()
            _check_name(name, f"environment variable {key}")
            values[name] = _convert(name, value, f"environment variable {key}")

    for name, value in (overrides or {}).items():
        _check_name(name, "command-line override")
        values[name] = _convert(name, value, "command-line override")

    return Config(**values)


def with_settings(cfg: Config, settings: Mapping[str, Any], source: str) -> Config:
    """A new checked Config with some settings changed (used by the sweep)."""
    values = cfg.to_dict()
    for name, value in settings.items():
        _check_name(name, source)
        values[name] = _convert(name, value, source)
    return Config(**values)


def parse_overrides(items: list[str] | None) -> dict[str, str]:
    """Turn ["seed=1", "threshold=0.3"] into a dict."""
    result = {}
    for item in items or []:
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must look like name=value")
        name, value = item.split("=", 1)
        result[name.strip()] = value.strip()
    return result
