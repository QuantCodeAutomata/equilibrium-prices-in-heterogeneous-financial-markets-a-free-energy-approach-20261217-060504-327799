"""Small helpers shared by the experiment scripts: results directory, aggregate tables and figure saving."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows indexed by setting, never by date or bar) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write a dictionary of scalar summary metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, default=float))
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save a static figure to results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
