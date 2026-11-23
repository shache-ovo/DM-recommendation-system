import pandas as pd
import pytest

from dmrec.kmeans_lsh import filter_candidates, summarize_candidates


@pytest.fixture
def labels():
    # ID 순서와 idx 순서를 일부러 다르게 한다. 마지막 기준 레시피는 LSH 후보가 없다.
    return pd.DataFrame({
        "recipe_id": [700, 20, 50, 80, 900], "recipe_idx": [2, 0, 1, 3, 4],
        "A_type_k20": [4, 4, -1, -1, 7], "calories": [50., 100., 10., 30., 90.],
    })


@pytest.fixture
def neighbors():
    return pd.DataFrame({
        "recipe_id": [20, 20, 50, 700], "neighbor_recipe_id": [700, 50, 80, 20],
        "recipe_idx": [0, 0, 1, 2], "neighbor_recipe_idx": [2, 1, 3, 0],
        "rank": [1, 2, 1, 1], "jaccard": [.8, .6, .7, .8],
    })


def test_join_uses_both_recipe_ids_and_does_not_match_unclassified(labels, neighbors):
    pairs = filter_candidates(neighbors, labels, "A_type_k20")
    assert pairs.same_cluster.tolist() == [True, False, False, True]
    pd.testing.assert_frame_equal(pairs[neighbors.columns], neighbors)
    summary = summarize_candidates(pairs, labels, "A_type_k20")
    assert summary["query_count"] == 5
    assert summary["queries_with_lsh_candidates"] == 3
    assert summary["kept_pairs"] == 2
    assert summary["queries_with_candidates"] == 2
    assert summary["mean_candidates_all_queries"] == .4


def test_incompatible_mapping_and_duplicate_ids_fail(labels, neighbors):
    with pytest.raises(ValueError, match="유일"):
        filter_candidates(neighbors, pd.concat([labels, labels.iloc[[0]]]), "A_type_k20")
    wrong = neighbors.copy()
    wrong.loc[0, "neighbor_recipe_idx"] = 1
    with pytest.raises(ValueError, match="대응"):
        filter_candidates(wrong, labels, "A_type_k20")
    wrong.loc[0, "neighbor_recipe_id"] = 123456
    with pytest.raises(ValueError, match="없는"):
        filter_candidates(wrong, labels, "A_type_k20")


def test_calorie_filter_is_optional_and_does_not_replace_cluster_filter(labels, neighbors):
    pairs = filter_candidates(neighbors, labels, "A_type_k20", calorie_drop=.2)
    assert pairs.passes_filter.tolist() == [True, False, False, False]
    equal = labels.copy()
    equal.loc[equal.recipe_id == 700, "calories"] = 100.
    assert not filter_candidates(neighbors, equal, "A_type_k20", calorie_drop=0).passes_filter.any()
    with pytest.raises(ValueError, match="비율"):
        filter_candidates(neighbors, labels, "A_type_k20", calorie_drop=1)
