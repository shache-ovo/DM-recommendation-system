"""A, B, C 태그 구성의 K-means 비교와 recipe_id 기준 군집표 내보내기."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from dmrec.kmeans import (  # noqa: E402
    compare_recipes, find_knee, fit_clusters, full_labels, get_case_tags,
    make_vectors, prepare_recipes, summarize_clusters,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, default=REPO_ROOT / "data/processed/recipes.csv")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/kmeans.yaml")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/processed/kmeans")
    parser.add_argument("--reports", type=Path, default=REPO_ROOT / "reports")
    parser.add_argument("--threads", type=int, default=1, help="수치 연산 스레드 수")
    parser.add_argument("--knee-only", action="store_true", help="저장된 kmeans_scores.csv에서 knee만 계산, 학습 생략")
    args = parser.parse_args()
    if args.knee_only:
        save_knee_results(pd.read_csv(args.reports / "tables/kmeans_scores.csv"), args.reports)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not set(config["export_k"]).issubset(config["k_values"]):
        parser.error("export_k는 k_values에 포함되어야 한다")
    if config["silhouette_sample"] < 2 or args.threads < 1:
        parser.error("silhouette_sample은 2 이상, threads는 1 이상이어야 한다")
    recipe_data = prepare_recipes(pd.read_csv(args.recipes))
    recipe_labels = recipe_data[["recipe_id", "recipe_idx", "name", "calories"]].copy()
    score_rows, vector_rows, summaries, comparisons = [], [], [], []

    with threadpool_limits(limits=args.threads):
        for case, tags in get_case_tags(recipe_data).items():
            tfidf, vectors, use_rows = make_vectors(tags)
            vector_rows.append({
                "case": case, "recipe_count": len(tags), "tag_count": vectors.shape[1],
                "classified_count": int(use_rows.sum()), "unclassified_count": int((~use_rows).sum()),
            })
            for k in config["k_values"]:
                print(f"{case}, k={k}: fitting", flush=True)
                model, scores = fit_clusters(vectors[use_rows], k, config)
                score_rows.append({"case": case, "k": k, **scores})
                print(f"  inertia={scores['inertia']:.4f}, silhouette={scores['silhouette']:.4f}", flush=True)
                if k not in config["export_k"]:
                    continue
                labels = full_labels(use_rows, model.labels_)
                recipe_labels[f"{case}_k{k}"] = labels
                summary = summarize_clusters(model, tfidf.get_feature_names_out(), config["top_tags"])
                summary.insert(0, "k", k)
                summary.insert(0, "case", case)
                summaries.append(summary)
                comparison = compare_recipes(
                    recipe_data, labels, summary, config["base_recipe_ids"],
                    config["random_examples"], config["seed"],
                )
                comparison.insert(0, "k", k)
                comparison.insert(0, "case", case)
                comparisons.append(comparison)

    args.output.mkdir(parents=True, exist_ok=True)
    tables = args.reports / "tables"
    figures = args.reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    score_table = pd.DataFrame(score_rows)
    recipe_labels.to_csv(args.output / "recipe_clusters.csv", index=False, encoding="utf-8-sig")
    score_table.to_csv(tables / "kmeans_scores.csv", index=False)
    pd.DataFrame(vector_rows).to_csv(tables / "kmeans_vectors.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(tables / "kmeans_clusters.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(tables / "kmeans_recipe_compare.csv", index=False, encoding="utf-8-sig")
    save_knee_results(score_table, args.reports)

    fig, axes = plt.subplots(3, 2, figsize=(11, 11))
    for row, (case, scores) in enumerate(score_table.groupby("case", sort=False)):
        for col, (metric, title) in enumerate([("inertia", "Inertia"), ("silhouette", "Silhouette")]):
            axes[row, col].plot(scores["k"], scores[metric], marker="o")
            axes[row, col].set(title=f"{case}: {title}", xlabel="k", ylabel=title)
            axes[row, col].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "kmeans_k_comparison.png", dpi=160)
    plt.close(fig)

    save_run_info(args, config, len(recipe_data))
    print(f"Saved labels: {args.output / 'recipe_clusters.csv'}")


def save_knee_results(score_table: pd.DataFrame, reports: Path):
    """설정별 knee 후보, 거리 계산표, 설명용 그림을 저장한다."""
    tables, figures = reports / "tables", reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    groups = list(score_table.groupby("case", sort=False))
    if not groups:
        raise ValueError("계산할 설정별 점수 행이 없다")
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), squeeze=False)
    summary_rows, details = [], []
    try:
        for ax, (case, scores) in zip(axes[0], groups):
            knee_k, data = find_knee(scores)
            chosen = data.loc[data["is_knee"]]
            summary_rows.append({
                "case": case, "knee_k": knee_k,
                "distance": float(chosen["distance"].iloc[0]) if knee_k is not None else float("nan"),
                "k_min": int(data["k"].min()), "k_max": int(data["k"].max()),
            })
            details.append(data)
            ax.plot(data["k_scaled"], data["inertia_scaled"], marker="o", label="Inertia curve")
            ax.plot(data["k_scaled"].iloc[[0, -1]], data["inertia_scaled"].iloc[[0, -1]],
                    "--", color="gray", label="Endpoint line")
            if knee_k is not None:
                x, y = chosen[["k_scaled", "inertia_scaled"]].iloc[0]
                gap = (1 - x - y) / 2
                ax.plot([x, x + gap], [y, y + gap], ":", color="tab:red")
                ax.scatter([x], [y], color="tab:red", zorder=3, label=f"Knee: k={knee_k}")
                ax.annotate(f"k={knee_k}", (x, y), xytext=(8, -16), textcoords="offset points")
            ax.set(title=case, xlabel="k scaled to 0-1", ylabel="Inertia scaled to 0-1")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            print(f"{case}: knee k={knee_k if knee_k is not None else 'not found'}", flush=True)
        summary = pd.DataFrame(summary_rows).astype({"knee_k": "Int64"})
        summary.to_csv(tables / "kmeans_knee_summary.csv", index=False)
        pd.concat(details, ignore_index=True).to_csv(tables / "kmeans_knee_scores.csv", index=False)
        fig.tight_layout()
        fig.savefig(figures / "kmeans_knee.png", dpi=160)
    finally:
        plt.close(fig)


def save_run_info(args, config, recipe_count):
    """실제 입력과 실행 환경을 기록한다."""
    tracked_inputs = [args.recipes, args.config, REPO_ROOT / "src/dmrec/kmeans_tags.py", REPO_ROOT / "src/dmrec/kmeans.py", Path(__file__)]
    input_hashes = {}
    for path in tracked_inputs:
        with path.open("rb") as handle:
            input_hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    metadata = {
        "run_time_utc": datetime.now(timezone.utc).isoformat(),
        "source": "local rerun of Colab experiment; not exported Colab labels",
        "base_commit": commit, "working_tree_changes": True,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML", "threadpoolctl"]},
        "config": config, "threads": args.threads, "sha256": input_hashes,
        "recipe_count": recipe_count,
        "note": "No final case or k selected. Cluster IDs are local to each case, k, and fit.",
    }
    (args.reports / "tables/kmeans_run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
