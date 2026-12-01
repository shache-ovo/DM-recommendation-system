import os
import sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
    
from dmrec.config import load_config, resolve_path
from dmrec.mf_data import build_candidates, load_split

def parse_args():
    p = argparse.ArgumentParser(description="ALS 학습 및 neighbors 점수")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--factors", "-f", type=int, default=8)
    p.add_argument("--reg", "-r", type=float, default=0.001)
    p.add_argument("--iters", "-i", type=int, default=20)
    p.add_argument("--alpha", "-a", type=float, default=20.0)
    return p.parse_args()


def main(args: argparse.Namespace):
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    mf_path = processed / "MF"
    mf_path.mkdir(parents=True, exist_ok=True)

    users = pd.read_csv(processed / "users.csv", usecols=["user_id", "user_idx"])
    items = pd.read_csv(processed / "recipes.csv", usecols=["recipe_id", "recipe_idx"])
    fit, query, seen, all_pos = load_split(processed, args.split, users, items)

    n_users = int(users["user_idx"].max()) + 1
    n_items = int(items["recipe_idx"].max()) + 1

    user_items = csr_matrix(
        (np.ones(len(fit), dtype=np.float32), (fit["user_idx"], fit["recipe_idx"])),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    # tag = f"als_f{args.factors}_a{args.alpha}_r{args.reg}_i{args.iters}"
    tag = "als"
    model = AlternatingLeastSquares(
        factors=args.factors, 
        regularization=args.reg,
        iterations=args.iters, 
        alpha=args.alpha,
        random_state=config["seed"]
    )
    model.fit(user_items, show_progress=False)
    model.save(mf_path / f"model_{tag}.npz")

    lsh = pd.read_csv(processed / "lsh_neighbors.csv", 
                                usecols=["recipe_idx", "neighbor_recipe_idx", "rank", "jaccard",])
    
    cand = build_candidates(
        query, lsh, seen, all_pos, fit, n_items,
        n_neg=config["lsh"]["neighbors_top_n"]-5, pop_exp=0.75, seed=config["seed"],
    )
    cand["score"] = np.sum(
        model.user_factors[cand["user_idx"]] *
        model.item_factors[cand["cand_idx"]],
        axis=1,
    )
    
    cand = cand.sort_values(
        ["cand_type", "user_idx", "query_idx", "score", "cand_idx"],
        ascending=[True, True, True, False, True],
    )

    cand["rank"] = (
        cand.groupby(["user_idx", "query_idx"]).cumcount() + 1
    )
    
    cand = cand[["user_idx", "query_idx", "cand_idx", "score", "rank", "jaccard", "is_pos", "neighbor_rank", "cand_type"]]
    cand.to_csv(mf_path / f"scores_{tag}.csv", index=False)


if __name__ == "__main__":
    main(parse_args())
