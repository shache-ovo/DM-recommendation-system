import sys
import argparse
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD, dump

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path
from dmrec.mf_data import build_candidates, load_nonpositive, load_split

def parse_args():
    p = argparse.ArgumentParser(description="Surprise SVD(bias MF) 및 neighbors 점수")
    p.add_argument("--split", "-s", choices=["val", "test"], default="val")
    p.add_argument("--factors", "-f", type=int, default=16)
    p.add_argument("--reg", "-r", type=float, default=0.001)
    p.add_argument("--epochs", "-e", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--npos", action="store_true",
                   help="1~3점(interactions_seen_non_positive.csv)을 학습에 포함")
    return p.parse_args()


def main(args):
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    mf_path = processed / "MF"
    mf_path.mkdir(parents=True, exist_ok=True)

    users = pd.read_csv(processed / "users.csv", usecols=["user_id", "user_idx"])
    items = pd.read_csv(processed / "recipes.csv", usecols=["recipe_id", "recipe_idx"])

    fit, query, seen, all_pos = load_split(processed, args.split, users, items)

    if args.npos:
        npos = load_nonpositive(processed, users, items, query)
        fit = pd.concat([fit, npos], ignore_index=True)

    train_df = fit[["user_idx", "recipe_idx", "rating"]]
    reader = Reader(rating_scale=(1, 5))
    trainset = Dataset.load_from_df(train_df, reader).build_full_trainset()

    # tag = f"svd_f{args.factors}_e{args.epochs}_r{args.reg}_lr{args.lr}"
    tag = "svd"
    if args.npos:
        tag += "_npos"
    
    algo = SVD(
        n_factors=args.factors, 
        n_epochs=args.epochs, 
        lr_all=args.lr,
        reg_all=args.reg, 
        biased=True, 
        random_state=config["seed"], 
        verbose=False
    )
    algo.fit(trainset)
    dump.dump(mf_path / f"model_{tag}.pkl", algo=algo)
    
    lsh = pd.read_csv(processed / "lsh_neighbors.csv", 
                                    usecols=["recipe_idx", "neighbor_recipe_idx", "rank", "jaccard",])

    n_items = int(items["recipe_idx"].max()) + 1
    cand = build_candidates(
        query, lsh, seen, all_pos, fit, n_items,
        n_neg=config["lsh"]["neighbors_top_n"]-5, pop_exp=0.75, seed=config["seed"],
    )
    cand["score"] = cand.apply(
        lambda row: 
            algo.predict(uid=row["user_idx"], iid=row["cand_idx"]).est,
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