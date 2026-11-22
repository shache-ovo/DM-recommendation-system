"""model에서 공통적으로 사용하는 함수"""

import pandas as pd

def load_split(processed, split, users, items):
    def read(name):
        df = pd.read_csv(processed / f"interactions_{name}.csv")
        df = df.merge(users, on="user_id").merge(items, on="recipe_id")
        return df
    train, valid, test = read("train"), read("valid"), read("test")
    if split == "val":
        fit, query = train, valid
    else:
        fit, query = pd.concat([train, valid]), test
    seen = fit[["user_idx", "recipe_idx"]].drop_duplicates()
    return fit, query, seen

def build_candidates(query, lsh, seen):
    # query: user_idx, recipe_idx
    # lsh: recipe_idx, neighbor_recipe_idx, neighbor_rank, jaccard, est_jaccard
    neg = query.merge(lsh, on="recipe_idx") 
    neg = neg.rename(columns={"recipe_idx": "query_idx", "neighbor_recipe_idx": "cand_idx"})
    neg = neg.merge(seen, left_on=["user_idx", "cand_idx"],
                    right_on=["user_idx", "recipe_idx"], how="left", indicator=True)
    neg = neg[neg["_merge"] == "left_only"].drop(columns=["recipe_idx", "_merge"])
    neg["is_pos"] = 0
    pos = query.rename(columns={"recipe_idx": "query_idx"}).assign(
        cand_idx=lambda d: d["query_idx"], is_pos=1, neighbor_rank=0, jaccard=1.0)
    return pd.concat([neg, pos], ignore_index=True)
