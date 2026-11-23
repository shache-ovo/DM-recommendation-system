"""LSH 후보 양쪽의 recipe_id에 같은 실행에서 만든 군집표를 연결한다."""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_candidates(neighbors: pd.DataFrame, recipe_labels: pd.DataFrame,
                      cluster_column: str, calorie_drop: float | None = None) -> pd.DataFrame:
    """기존 순위, 유사도를 보존한다. -1은 미분류로, 같은 군집으로 보지 않는다."""
    if calorie_drop is not None and not 0 <= calorie_drop < 1:
        raise ValueError("칼로리 감소 비율은 0 이상, 1 미만이어야 한다")
    required = ["recipe_id", "recipe_idx", cluster_column]
    if calorie_drop is not None:
        required.append("calories")
    if recipe_labels["recipe_id"].duplicated().any() or recipe_labels["recipe_idx"].duplicated().any():
        raise ValueError("군집표의 recipe_id와 recipe_idx는 각각 유일해야 한다")
    if recipe_labels[required].isna().any().any():
        raise ValueError("군집표 필수 열에 누락된 값이 있다")
    for column in ["recipe_id", "recipe_idx", cluster_column]:
        values = recipe_labels[column].to_numpy()
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError(f"군집표 {column}는 정수여야 한다")
    if (recipe_labels["recipe_idx"] < 0).any() or (recipe_labels[cluster_column] < -1).any():
        raise ValueError("recipe_idx는 0 이상, 군집 번호는 -1 이상이어야 한다")
    if neighbors[["recipe_id", "neighbor_recipe_id"]].isna().any().any():
        raise ValueError("LSH 표의 recipe_id가 누락되었다")
    if neighbors.duplicated(["recipe_id", "neighbor_recipe_id"]).any():
        raise ValueError("LSH 표에 중복된 기준, 후보 쌍이 있다")

    # 행 번호가 아닌 원본 ID로 양쪽을 연결한다. idx도 있으면 대응을 검증한다.
    lookup = recipe_labels.set_index("recipe_id")
    pairs = neighbors.copy()
    for id_column, idx_column, label_column in [
        ("recipe_id", "recipe_idx", "cluster_id"),
        ("neighbor_recipe_id", "neighbor_recipe_idx", "neighbor_cluster_id"),
    ]:
        mapped_idx = pairs[id_column].map(lookup["recipe_idx"])
        if mapped_idx.isna().any():
            raise ValueError(f"군집표에 없는 {id_column}가 있다. 같은 전처리 산출물을 사용해야 한다")
        if idx_column in pairs and not pairs[idx_column].eq(mapped_idx).all():
            raise ValueError(f"{id_column}와 {idx_column}의 대응이 일치하지 않는다")
        pairs[label_column] = pairs[id_column].map(lookup[cluster_column]).astype("int64")
    pairs["same_cluster"] = (
        pairs["cluster_id"].ge(0) & pairs["neighbor_cluster_id"].ge(0)
        & pairs["cluster_id"].eq(pairs["neighbor_cluster_id"])
        & pairs["recipe_id"].ne(pairs["neighbor_recipe_id"])
    )
    pairs["passes_filter"] = pairs["same_cluster"]
    if calorie_drop is not None:
        pairs["calories"] = pairs["recipe_id"].map(lookup["calories"])
        pairs["neighbor_calories"] = pairs["neighbor_recipe_id"].map(lookup["calories"])
        valid = np.isfinite(pairs["calories"]) & np.isfinite(pairs["neighbor_calories"])
        valid &= pairs["calories"].gt(0) & pairs["neighbor_calories"].gt(0)
        enough_drop = pairs["neighbor_calories"].le(pairs["calories"] * (1 - calorie_drop))
        if calorie_drop == 0:
            enough_drop &= pairs["neighbor_calories"].lt(pairs["calories"])
        pairs["passes_filter"] &= valid & enough_drop
    return pairs


def summarize_candidates(pairs: pd.DataFrame, recipe_labels: pd.DataFrame, cluster_column: str) -> dict:
    """후보 0개인 기준 레시피도 분모에 포함한다. 이는 정확도가 아닌 후보 확보율이다."""
    all_ids = recipe_labels["recipe_id"]
    kept = pairs.loc[pairs["passes_filter"]]
    counts = kept.groupby("recipe_id").size().reindex(all_ids, fill_value=0)
    return {
        "variant": cluster_column, "query_count": len(all_ids), "input_pairs": len(pairs),
        "queries_with_lsh_candidates": int(pairs["recipe_id"].nunique()),
        "unclassified_queries": int(recipe_labels[cluster_column].eq(-1).sum()),
        "same_cluster_pairs": int(pairs["same_cluster"].sum()), "kept_pairs": len(kept),
        "kept_pair_pct": float(len(kept) / len(pairs) * 100) if len(pairs) else 0.0,
        "queries_with_candidates": int(counts.gt(0).sum()),
        "query_coverage_pct": float(counts.gt(0).mean() * 100),
        "mean_candidates_all_queries": float(counts.mean()),
        "median_candidates_all_queries": float(counts.median()),
    }
