"""Write every run down as it happens, one JSON line per run."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_commit() -> str:
    """The current Git commit, or 'unknown' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RunLog:
    def __init__(self, runs_dir: str | Path):
        self.path = Path(runs_dir) / "runs.jsonl"

    def log(
        self,
        run_id: str,
        settings: dict[str, Any],
        fingerprint: str,
        val_metrics: dict[str, Any],
        commit: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "run_id": run_id,
            "logged_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit if commit is not None else git_commit(),
            "data_fingerprint": fingerprint,
            "settings": settings,
            "val": val_metrics,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def best(self, metric: str, exclude_baseline: bool = True) -> dict[str, Any]:
        runs = [
            r
            for r in self.read()
            if not (exclude_baseline and r["settings"].get("model_type") == "baseline")
        ]
        if not runs:
            raise LookupError(f"No runs logged in {self.path}")
        return max(runs, key=lambda r: r["val"][metric])
