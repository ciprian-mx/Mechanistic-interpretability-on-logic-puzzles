"""Save the tables, figures and settings of a run in one predictable place."""

from __future__ import annotations

import json
import platform
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


class RunFolder:
    """The folder of one run: ``results/<experiment>/<run_mode>/``.

    On Colab every file is also copied to Google Drive, because the Colab disk is
    wiped when the session ends. Pilot and full runs have their own folders, so
    one can never overwrite the other.
    """

    def __init__(
        self,
        experiment: str,
        run_mode: str,
        results_root: str | Path = "results",
        drive_root: str | Path | None = None,
    ):
        self.local = Path(results_root) / experiment / run_mode
        self.drive = Path(drive_root) / experiment / run_mode if drive_root else None
        for folder in filter(None, (self.local, self.drive)):
            folder.mkdir(parents=True, exist_ok=True)

    def keep(self, path: Path) -> Path:
        """Copy a file that is already in the local folder to Drive as well."""
        if self.drive is not None:
            shutil.copy2(path, self.drive / path.name)
        return path

    def table(self, frame: pd.DataFrame, name: str) -> Path:
        """Save a table as ``name.csv``."""
        path = self.local / f"{name}.csv"
        frame.to_csv(path, index=False)
        return self.keep(path)

    def figure(self, fig: Any, name: str) -> Path:
        """Save a figure as ``name.png``."""
        path = self.local / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        return self.keep(path)

    def json(self, content: Any, name: str) -> Path:
        """Save settings or summary numbers as ``name.json``."""
        path = self.local / f"{name}.json"
        path.write_text(json.dumps(content, indent=2, default=_plain), encoding="utf-8")
        return self.keep(path)

    def arrays(self, name: str, **arrays: np.ndarray) -> Path:
        """Save raw numbers as a compressed ``name.npz``."""
        path = self.local / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        return self.keep(path)

    def find(self, file_name: str) -> Path | None:
        """Find a file of an earlier run, here or on Drive."""
        for folder in filter(None, (self.local, self.drive)):
            if (folder / file_name).exists():
                return folder / file_name
        return None

    def __repr__(self) -> str:
        copy = f", copied to {self.drive}" if self.drive else ""
        return f"RunFolder({self.local}{copy})"


def _plain(value: Any) -> Any:
    """Turn numpy values into plain Python so that json can write them."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot save {type(value).__name__} as JSON")


def set_seeds(seed: int) -> None:
    """Fix every random number generator that the experiments use."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def describe_environment() -> dict[str, str]:
    """Versions, hardware and code commit: everything needed to repeat a run."""
    import nnsight
    import transformers

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", *arguments], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else "unknown"

    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_uncommitted_changes": "yes"
        if git("status", "--porcelain", "src") not in ("", "unknown")
        else "no",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "nnsight": nnsight.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)",
    }
