"""태그 TF-IDF로 레시피를 군집화한다. Colab 실험을 실행 코드로 정리한 모듈."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from dmrec.kmeans_tags import TYPE_ADD_REGION_TAGS, TYPE_TAGS


def clean_tags(tags: list[str]) -> list[str]:
    """공백, 대소문자, 중복, 빈 문자열만 정리한다. 의미가 비슷한 태그도 합치지 않는다."""
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("tags는 문자열의 JSON 리스트여야 한다")
    return sorted({tag.strip().lower() for tag in tags if tag.strip()})


def prepare_recipes(recipes: pd.DataFrame) -> pd.DataFrame:
    """공유 전처리 결과의 추천 대상만 recipe_idx 순서로 준비한다."""
    data = recipes.loc[recipes["recipe_idx"] >= 0].copy()
    if data.empty:
        raise ValueError("recipe_idx >= 0인 추천 대상이 없다")
    for column in ["recipe_id", "recipe_idx"]:
        values = pd.to_numeric(data[column], errors="raise")
        if values.isna().any() or (values % 1 != 0).any() or values.duplicated().any():
            raise ValueError(f"{column}는 중복 없는 정수여야 한다")
        data[column] = values.astype("int64")
    data = data.sort_values("recipe_idx").reset_index(drop=True)
    data["all_tags"] = data["tags"].map(lambda value: clean_tags(json.loads(value)))
    data["type_tags"] = data["all_tags"].map(lambda tags: [tag for tag in tags if tag in TYPE_TAGS])
    data["region_tags"] = data["all_tags"].map(
        lambda tags: [tag for tag in tags if tag in TYPE_ADD_REGION_TAGS]
    )
    data["type_region_tags"] = [
        sorted(set(types) | set(regions))
        for types, regions in zip(data["type_tags"], data["region_tags"])
    ]
    return data


def get_case_tags(recipe_data: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "A_type": recipe_data["type_tags"],
        "B_type_region": recipe_data["type_region_tags"],
        "C_all": recipe_data["all_tags"],
    }


def keep_tags(tags):
    return tags


def make_vectors(tags: pd.Series):
    """전체 추천 대상을 IDF 분모에 포함한 후, 학습할 비어 있지 않은 행을 표시한다."""
    if not tags.map(bool).any():
        raise ValueError("사용할 태그가 하나도 없다")
    model = TfidfVectorizer(
        analyzer=keep_tags, token_pattern=None, lowercase=False,
        binary=True, min_df=1, max_df=1.0, norm="l2",
    )
    vectors = model.fit_transform(tags)
    use_rows = tags.map(len).gt(0).to_numpy()
    return model, vectors, use_rows


def fit_clusters(vectors, k: int, config: dict):
    if not 2 <= k < vectors.shape[0]:
        raise ValueError("k는 2 이상, 학습 레시피 수 미만으로 지정한다")
    model = KMeans(
        n_clusters=k, init="k-means++", n_init=config["n_init"],
        max_iter=config["max_iter"], random_state=config["seed"],
    )
    labels = model.fit_predict(vectors)
    sizes = np.bincount(labels, minlength=k)
    # Colab와 동일하게, 실루엣 계산에만 표본을 사용한다.
    sample_count = min(config["silhouette_sample"], vectors.shape[0])
    sample_rows = np.random.RandomState(config["seed"]).permutation(vectors.shape[0])[:sample_count]
    sample_labels = labels[sample_rows]
    score = float("nan")
    if 1 < len(np.unique(sample_labels)) < sample_count:
        score = silhouette_score(
            vectors, labels, metric="euclidean", sample_size=sample_count,
            random_state=config["seed"],
        )
    return model, {
        "inertia": float(model.inertia_), "silhouette": float(score),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_pct": float(sizes.max() / len(labels) * 100),
    }


def find_knee(scores: pd.DataFrame) -> tuple[int | None, pd.DataFrame]:
    """k와 inertia를 0~1로 맞추고 양 끝 직선 아래의 거리가 가장 큰 k를 찾는다."""
    data = scores.sort_values("k").reset_index(drop=True).copy()
    k_values = data["k"].to_numpy(dtype=float)
    inertia = data["inertia"].to_numpy(dtype=float)
    if not len(data) or not np.isfinite(k_values).all() or not np.isfinite(inertia).all():
        raise ValueError("k와 inertia는 비어 있지 않은 유한한 값이어야 한다")
    if (k_values < 2).any() or (k_values % 1 != 0).any() or data["k"].duplicated().any():
        raise ValueError("k는 중복 없는 2 이상의 정수여야 한다")
    if (inertia < 0).any() or (np.diff(inertia) > 0).any():
        raise ValueError("inertia는 0 이상이고 k가 커질수록 증가하지 않아야 한다")

    # k 간격이 일정하지 않으므로 행 번호 대신 실제 k 값으로 거리를 계산한다.
    k_range = k_values[-1] - k_values[0]
    inertia_range = inertia[0] - inertia[-1]
    data["k_scaled"] = (k_values - k_values[0]) / k_range if k_range else 0.0
    data["inertia_scaled"] = (inertia - inertia[-1]) / inertia_range if inertia_range else 0.0
    data["distance"] = 0.0
    data["is_knee"] = False
    if len(data) < 3 or inertia_range == 0:
        return None, data

    # 정규화한 양 끝은 (0, 1), (1, 0)이므로 직선은 x + y = 1이다.
    data["distance"] = (1 - data["k_scaled"] - data["inertia_scaled"]) / np.sqrt(2)
    data.loc[[0, len(data) - 1], "distance"] = 0.0
    best_row = data["distance"].idxmax()
    # 직선이나 위로 휜 곡선에서는 knee를 강제로 고르지 않는다.
    if data.loc[best_row, "distance"] <= 1e-12:
        return None, data
    data.loc[best_row, "is_knee"] = True
    return int(data.loc[best_row, "k"]), data


def full_labels(use_rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """제외한 행에 -1을 넣고 원래 recipe_idx 순서를 유지한다."""
    if np.count_nonzero(use_rows) != len(labels):
        raise ValueError("학습 행 수와 군집 번호 수가 일치하지 않는다")
    result = np.full(len(use_rows), -1, dtype=np.int64)
    result[use_rows] = labels
    return result


def summarize_clusters(model, tag_names: np.ndarray, top_n: int = 6) -> pd.DataFrame:
    sizes = np.bincount(model.labels_, minlength=model.n_clusters)
    rows = []
    for cluster_id, count in enumerate(sizes):
        weights = model.cluster_centers_[cluster_id]
        order = weights.argsort()[::-1]
        top_tags = [str(tag_names[i]) for i in order if weights[i] > 0][:top_n]
        rows.append({
            "cluster_id": cluster_id, "recipe_count": int(count),
            "recipe_pct": float(count / len(model.labels_) * 100),
            "top_tags": ", ".join(top_tags),
        })
    return pd.DataFrame(rows).sort_values("recipe_count", ascending=False).reset_index(drop=True)


def compare_recipes(recipe_data, labels, summary, base_ids, sample_count=3, seed=42):
    """관찰용 군집 예시. LSH 추천이나 정확도 평가로 해석하지 않는다."""
    rows = []
    for recipe_id in base_ids:
        base = recipe_data.loc[recipe_data["recipe_id"] == recipe_id]
        if base.empty:
            continue
        base_row = base.index[0]
        cluster_id = int(labels[base_row])
        group = recipe_data.loc[(labels == cluster_id) & (cluster_id >= 0)]
        others = group.loc[group["recipe_id"] != recipe_id]
        sample = others.sample(n=min(sample_count, len(others)), random_state=seed)
        top_tags = "" if cluster_id < 0 else summary.set_index("cluster_id").loc[cluster_id, "top_tags"]
        rows.append({
            "base_recipe_id": recipe_id, "base_name": base.iloc[0]["name"],
            "cluster_id": cluster_id, "cluster_recipe_count": len(group), "top_tags": top_tags,
            "random_examples": " / ".join(f"{row.recipe_id}: {row.name}" for row in sample.itertuples()),
        })
    return pd.DataFrame(rows)
