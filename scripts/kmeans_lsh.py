"""LSH 후보를 여섯 K-means 설정으로 각각 필터링하고 후보 확보율을 비교한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from dmrec.kmeans_lsh import filter_candidates, summarize_candidates  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", type=Path, default=REPO_ROOT / "data/processed/lsh_neighbors.csv")
    parser.add_argument("--clusters", type=Path, default=REPO_ROOT / "data/processed/kmeans/recipe_clusters.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data/processed/kmeans")
    parser.add_argument("--reports", type=Path, default=REPO_ROOT / "reports/tables")
    parser.add_argument("--calorie-drop", type=float, default=None,
                        help="예: 0.1은 10%% 이상 감소. 생략하면 군집 조건만 비교")
    args = parser.parse_args()
    neighbors = pd.read_csv(args.neighbors)
    recipe_labels = pd.read_csv(args.clusters)
    variants = [column for column in recipe_labels if column.startswith(("A_type_k", "B_type_region_k", "C_all_k"))]
    if not variants:
        parser.error("군집 번호 열이 없다")
    args.output.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.calorie_drop is None else f"_calorie_{args.calorie_drop:g}"
    summary_rows, example_tables = [], []
    for variant in variants:
        pairs = filter_candidates(neighbors, recipe_labels, variant, args.calorie_drop)
        summary_rows.append(summarize_candidates(pairs, recipe_labels, variant))
        kept = pairs.loc[pairs["passes_filter"]].copy()
        kept.to_csv(args.output / f"lsh_{variant}{suffix}.csv.gz", index=False, compression="gzip")
        # 앞서 살펴본 네 레시피의 LSH 후보 전체에 통과 여부를 표시한다.
        examples = pairs.loc[pairs["recipe_id"].isin([3471, 62, 112, 142])].copy()
        examples.insert(0, "variant", variant)
        for id_column, name_column in [("recipe_id", "name"), ("neighbor_recipe_id", "neighbor_name")]:
            examples[name_column] = examples[id_column].map(recipe_labels.set_index("recipe_id")["name"])
        example_tables.append(examples)
        print(f"{variant}: {len(neighbors)} -> {len(kept)} pairs", flush=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.reports / f"kmeans_lsh_summary{suffix}.csv", index=False)
    pd.concat(example_tables, ignore_index=True).to_csv(args.reports / f"kmeans_lsh_examples{suffix}.csv", index=False, encoding="utf-8-sig")
    hashes = {}
    for path in [args.neighbors, args.clusters, Path(__file__), REPO_ROOT / "src/dmrec/kmeans_lsh.py"]:
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = {"calorie_drop": args.calorie_drop, "variants": variants, "sha256": hashes,
                "note": "Candidate availability only, not substitute accuracy or MF recommendation quality."}
    (args.reports / f"kmeans_lsh_run{suffix}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
