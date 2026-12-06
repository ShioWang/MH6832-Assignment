"""Small shared helpers for reproducible data files and assignment plots."""

import csv
import json
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "pdf.fonttype": 42,
    "figure.figsize": (7.2, 2.35), "savefig.dpi": 180,
})


def output_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write a table with no rows.")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, output, basename):
    fig.tight_layout(pad=0.6)
    fig.savefig(output / f"{basename}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{basename}.png")
    plt.close(fig)


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": matplotlib.__version__}


def action_labels(market, policy):
    return [market.action_names[int(a)] for a in policy]
