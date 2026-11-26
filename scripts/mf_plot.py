from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path  # noqa: E402

MODELS = {
    "ALS": "metrics_scores_als.json",
    "SVD": "metrics_scores_svd.json",
    "SVD + non-positive": "metrics_scores_svd_npos.json",
}
CANDIDATE_TYPES = ("lsh", "rand", "pop")
TYPE_LABELS = ("LSH", "Random", "Popular")
METRICS = ("AUC", "MRR", "HR@5", "NDCG@5")
COLORS = ("#2a78d6", "#1baa9c", "#eaa300")
GRID = "#e4e3df"


def load_results(tables: Path) -> tuple[dict[str, dict], int, int]:
    results = {}
    metadata = set()
    for model, filename in MODELS.items():
        with (tables / filename).open(encoding="utf-8") as f:
            data = json.load(f)
        metadata.add((data["n_queries"], data["n_neg"]))
        
        for candidate_type in CANDIDATE_TYPES:
            for metric in METRICS:
                value = data[candidate_type][metric]
                if not np.isfinite(value):
                    raise ValueError(f"{filename}: {candidate_type}.{metric} is not finite")
        results[model] = data

    if len(metadata) != 1:
        raise ValueError("MF metric files must use the same query and negative counts")
    n_queries, n_neg = metadata.pop()
    return results, int(n_queries), int(n_neg)


def chance_ndcg(k: int, n_neg: int) -> float:
    n_candidates = n_neg + 1
    dcg = sum(1 / np.log2(rank + 1) for rank in range(1, min(k, n_candidates) + 1))
    return float(dcg / n_candidates)


def main() -> None:
    config = load_config()
    tables = REPO_ROOT / "reports" / "tables"
    figures = resolve_path(config, "figures_dir")
    results, n_queries, n_neg = load_results(tables / "MF")
    figures.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    x = np.arange(len(CANDIDATE_TYPES))
    width = 0.2
    chance_values = results["ALS"]["chance"]

    for ax, metric in zip(axes.flat, METRICS):
        for model_index, (model, data) in enumerate(results.items()):
            values = [
                data[candidate_type][metric] 
                for candidate_type in CANDIDATE_TYPES
            ]
            offset = (model_index - (len(MODELS) - 1) / 2) * width
            
            ax.bar(x + offset, values, width, color=COLORS[model_index])

        baseline = chance_values.get(metric)
        
        if baseline is None and metric.startswith("NDCG@"):
            baseline = chance_ndcg(int(metric.split("@")[1]), n_neg)
        
        if baseline is None:
            raise ValueError(f"No chance baseline available for {metric}")
        
        ax.axhline(baseline, color="#555555", linestyle="--", linewidth=1.2)
        ax.set_title(metric, loc="left", fontsize=10)
        ax.set_xticks(x, TYPE_LABELS)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8, colors="#52514e")

    handles = [
        Patch(facecolor=color, label=model)
        for (model, _), color in zip(results.items(), COLORS)
    ]
    handles.append(Line2D([0], [0], color="#555555", linestyle="--", label="Chance"))
    fig.suptitle(
        f"MF ranking metrics by candidate set ({n_queries:,} queries, {n_neg} negatives/type)",
        fontsize=12,
    )
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.subplots_adjust(wspace=0.1)

    output = figures / "mf_metrics_comparison.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
