import json

import numpy as np
import pandas as pd
import pytest

from dmrec.kmeans import clean_tags, find_knee, full_labels, get_case_tags, make_vectors, prepare_recipes


def test_cleanup_preserves_distinct_aliases_and_whole_hyphenated_tags():
    assert clean_tags([" ", "PIZZA", "pizza", "lasagne", "lasagna", "pasta-elbow-macaroni"]) == [
        "lasagna", "lasagne", "pasta-elbow-macaroni", "pizza"
    ]
    with pytest.raises(ValueError):
        clean_tags("pizza")


def test_case_selection_sorts_shared_ids_and_keeps_empty_rows():
    data = pd.DataFrame({
        "recipe_id": [700, 20, 999, 50], "recipe_idx": [2, 0, -1, 1],
        "tags": [json.dumps([""]), json.dumps(["pizza", "italian", "healthy"]), "[]", '["american"]'],
    })
    recipes = prepare_recipes(data)
    assert recipes.recipe_id.tolist() == [20, 50, 700]
    cases = get_case_tags(recipes)
    assert cases["A_type"].tolist() == [["pizza"], [], []]
    assert cases["B_type_region"].tolist() == [["italian", "pizza"], ["american"], []]
    assert cases["C_all"].iloc[0] == ["healthy", "italian", "pizza"]
    assert full_labels(np.array([True, False, True]), np.array([4, 7])).tolist() == [4, -1, 7]
    with pytest.raises(ValueError, match="recipe_"):
        prepare_recipes(pd.concat([data, data.iloc[[0]]]))


def test_tfidf_keeps_empty_documents_in_idf_denominator():
    model, vectors, use_rows = make_vectors(pd.Series([["pizza"], ["pizza", "salads"], []]))
    assert model.get_feature_names_out().tolist() == ["pizza", "salads"]
    np.testing.assert_allclose(model.idf_, [np.log(4 / 3) + 1, np.log(4 / 2) + 1])
    assert use_rows.tolist() == [True, True, False]
    assert vectors[2].nnz == 0
    with pytest.raises(ValueError, match="태그"):
        make_vectors(pd.Series([[], []]))


def test_knee_uses_actual_k_spacing_and_is_independent_of_inertia_units():
    scores = pd.DataFrame({"k": [20, 5, 50, 10], "inertia": [20., 100., 0., 50.]})
    knee_k, details = find_knee(scores)
    assert knee_k == 20
    assert details.loc[details.is_knee, "k"].tolist() == [20]
    # 행 번호를 등간격으로 취급하면 k=10이 되므로 실제 k 간격을 쓰는지 확인한다.
    scaled = scores.assign(inertia=scores.inertia * 1000 + 5000)
    assert find_knee(scaled)[0] == knee_k
    np.testing.assert_allclose(find_knee(scaled)[1].distance, details.distance)


@pytest.mark.parametrize("k_values,inertia", [
    ([5, 20, 50], [100., 100., 100.]),
    ([5, 20, 50], [90., 60., 0.]),
    ([5, 50], [100., 10.]),
])
def test_knee_does_not_force_a_choice_without_a_bend(k_values, inertia):
    knee_k, details = find_knee(pd.DataFrame({"k": k_values, "inertia": inertia}))
    assert knee_k is None
    assert not details.is_knee.any()


def test_knee_rejects_invalid_or_non_decreasing_input():
    with pytest.raises(ValueError, match="inertia"):
        find_knee(pd.DataFrame({"k": [5, 10, 20], "inertia": [100., 50., 60.]}))
    with pytest.raises(ValueError, match="중복"):
        find_knee(pd.DataFrame({"k": [5, 5, 20], "inertia": [100., 50., 10.]}))
