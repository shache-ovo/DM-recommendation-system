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

def evaluate(cand, neg_type, ks={5, 10}):
    key = ["user_idx", "query_idx"]
    pos = cand[cand.is_pos == 1][key + ["score"]].rename(columns={"score": "pos_score"})
    neg = cand[(cand.is_pos == 0) & (cand.cand_type == neg_type)].merge(pos, on=key)
    if pos.empty or neg.empty:
        raise ValueError(f"No positive/negative rows available for candidate type {neg_type!r}")

    neg["gt"] = (neg.score > neg.pos_score).astype(float)
    neg["eq"] = (neg.score == neg.pos_score).astype(float)
    g = neg.groupby(key)
    n_gt, n_eq = g["gt"].sum(), g["eq"].sum()
    n_neg = g.size()
    rank = 1 + n_gt + 0.5 * n_eq
    out = {"AUC": float((1 - (n_gt + 0.5 * n_eq) / n_neg).mean()),
           "MRR": float((1 / rank).mean())}
    for k in ks:
        out[f"HR@{k}"] = float((rank <= k).mean())
        out[f"NDCG@{k}"] = float(np.where(rank <= k, 1 / np.log2(rank + 1), 0).mean())
    return out, rank


def main(args):
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    tables = REPO_ROOT / "reports" / "tables"
    name = Path(args.score).stem
    cand = pd.read_csv(processed / "MF" /args.score)
    required = {"user_idx", "query_idx", "score", "is_pos", "cand_type"}
    missing = required.difference(cand.columns)
    if missing:
        raise ValueError(f"Score file is missing required columns: {', '.join(sorted(missing))}")

    ks = {5}
    pos_counts = cand[cand.is_pos == 1].groupby(["user_idx", "query_idx"]).size()
    if pos_counts.empty or not pos_counts.eq(1).all():
        raise ValueError("Expected exactly one positive candidate per query")

    expected_queries = pos_counts.index
    n_neg_counts = {
        t: cand[(cand.is_pos == 0) & (cand.cand_type == t)]
        .groupby(["user_idx", "query_idx"]).size()
        for t in ("lsh", "rand", "pop")
    }
    if any(counts.empty or counts.nunique() != 1 for counts in n_neg_counts.values()):
        raise ValueError("Expected a fixed, non-zero negative count per query and candidate type")
    if any(not counts.index.equals(expected_queries) for counts in n_neg_counts.values()):
        raise ValueError("Candidate types do not contain the same query set as the positives")

    n_neg_values = {int(counts.iloc[0]) for counts in n_neg_counts.values()}
    if len(n_neg_values) != 1:
        raise ValueError("Candidate types must use the same negative count")
    n_neg = n_neg_values.pop()
    n_queries = int(len(pos_counts))

    result = {"n_queries": n_queries, "n_neg": n_neg}
    ranks = {}
    for t in ("lsh", "rand", "pop"):
        result[t], ranks[t] = evaluate(cand, t, ks)
    if any(not ranks[t].index.equals(expected_queries) for t in ranks):
        raise ValueError("Candidate types do not contain the same query set")

    mf_table_path = tables / "MF"
    mf_table_path.mkdir(parents=True, exist_ok=True)

    result["chance"] = {"AUC": 0.5, "MRR": float(np.mean(1 / np.arange(1, n_neg + 2))),
                        **{f"HR@{k}": min(k, n_neg + 1) / (n_neg + 1) for k in ks}}
    with (mf_table_path / f"metrics_{name}.json").open("w") as f:
        json.dump(result, f, indent=2)

    r = pd.DataFrame({f"rank_{t}": ranks[t] for t in ranks}).reset_index()
    
    r.to_csv(mf_table_path / f"mf_eval_{name}.csv", index=False)

if __name__ == "__main__":
    main(parse_args())