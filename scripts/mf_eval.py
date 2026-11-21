import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import json

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path

def parse_args():
    p = argparse.ArgumentParser(description="MF 평가")
    p.add_argument("--score", "-s", type=str, default="scores_als.csv")
    return p.parse_args()

def evaluate(cand, ks=(5, 10), warm_items=None):
    if warm_items is not None:
        cand = cand[(cand["is_pos"] == 1) | cand["cand_idx"].isin(warm_items)]
    key = ["user_idx", "query_idx"]
    pos = cand[cand.is_pos == 1][key + ["score"]].rename(columns={"score": "pos_score"})
    neg = cand[cand.is_pos == 0].merge(pos, on=key)
    g = neg.groupby(key)
    n_gt = g.apply(lambda d: (d.score > d.pos_score).sum())
    n_eq = g.apply(lambda d: (d.score == d.pos_score).sum())
    rank = 1 + n_gt + 0.5 * n_eq
    out = {"MRR": (1 / rank).mean()}
    for k in ks:
        out[f"HR@{k}"] = (rank <= k).mean()
        out[f"NDCG@{k}"] = np.where(rank <= k, 1 / np.log2(rank + 1), 0).mean()
    return out, rank

def main(args: argparse.Namespace):
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    tables = REPO_ROOT / "reports" / "tables"
    # figures = resolve_path(config, "figures_dir")
    cand = pd.read_csv(processed / args.score)
    metrics_all, ranks = evaluate(cand)
    metrics_warm, _   = evaluate(cand[(cand.is_pos == 1) | (cand.is_warm == 1)])
    json.dump({"all": metrics_all, "warm_neg": metrics_warm}, open(tables / f"metrics_{args.score.split('.csv')[0]}.json", "w"))
    cand = cand.merge(ranks.rename("rank"), left_on=["user_idx", "query_idx"], right_index=True)
    cand.to_csv(tables / f"mf_eval_{args.score.split('.csv')[0]}.csv", index=False)

if __name__ == "__main__":
    main(parse_args())