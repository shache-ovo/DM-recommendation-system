import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from dmrec.config import load_config, resolve_path

FACTORS = 64
REGULARIZATION = 0.01
ITERATIONS = 20

def main():
    config = load_config()
    processed = resolve_path(config, "processed_dir")

    users = pd.read_csv(processed / "users.csv", usecols=["user_id", "user_idx"])
    items = pd.read_csv(processed / "recipes.csv", usecols=["recipe_id", "recipe_idx"])
    train = pd.read_csv(processed / "interactions_train.csv", usecols=["user_id", "recipe_id"])

    n_users = int(users["user_idx"].max()) + 1
    n_items = int(items["recipe_idx"].max()) + 1
    
    train = train.merge(users[["user_id", "user_idx"]], on="user_id")
    train = train.merge(items[["recipe_id", "recipe_idx"]], on="recipe_id")

    user_items = csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train["user_idx"], train["recipe_idx"])),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    model = AlternatingLeastSquares(
        factors=FACTORS,
        regularization=REGULARIZATION,
        iterations=ITERATIONS,
        random_state=config["seed"],
    )
    model.fit(user_items, show_progress=False)
    model.save(str(processed / f"als_model_{FACTORS}_{REGULARIZATION}_{ITERATIONS}.npz"))

    # validation 레시피의 LSH neighbor를 해당 user의 ALS 점수로 정렬
    
    valid = pd.read_csv(processed / "interactions_valid.csv", usecols=["user_id", "recipe_id"])
    valid = valid.merge(users[["user_id", "user_idx"]], on="user_id")
    lsh_neighbors = pd.read_csv(processed / "lsh_neighbors.csv", 
                                usecols=["recipe_id", "recipe_idx", 
                                         "neighbor_recipe_id", "neighbor_recipe_idx", 
                                         "rank", "jaccard"])
    
    val_neighbors = valid.merge(lsh_neighbors, on="recipe_id")
    val_neighbors = val_neighbors.rename(
        columns={
            "recipe_id": "val_recipe_id",
            "recipe_idx": "val_recipe_idx",
            "rank": "neighbor_rank",
        }
    )
    
    user_vectors = model.user_factors[val_neighbors["user_idx"]]
    item_vectors = model.item_factors[val_neighbors["item_idx"]]
    val_neighbors["als_score"] = np.sum(user_vectors * item_vectors, axis=1)

    val_neighbors = val_neighbors.sort_values(
        ["user_idx", "als_score", "neighbor_recipe_idx"],
        ascending=[True, False, True],
    )
    val_neighbors["als_rank"] = (
        val_neighbors.groupby(["user_id", "val_recipe_id"]).cumcount() + 1
    )
    val_neighbors[
        [
            "user_id", "user_idx", "val_recipe_id", "val_recipe_idx",
            "neighbor_recipe_id", "neighbor_recipe_idx",
            "als_score", "als_rank",
        ]
    ].to_csv(processed / f"val_neighbor_scores_{FACTORS}_{REGULARIZATION}_{ITERATIONS}.csv", index=False)


if __name__ == "__main__":
    main()
