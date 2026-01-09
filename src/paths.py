from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    models_dir: Path
    results_dir: Path

    @staticmethod
    def from_repo_root(root: Path) -> "ProjectPaths":
        data_dir = root / "data"
        models_dir = root / "models"
        results_dir = root / "results"
        data_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        return ProjectPaths(root=root, data_dir=data_dir, models_dir=models_dir, results_dir=results_dir)
