"""선택된 reranking 설정으로 추천 예시를 출력한다."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dmrec.config import load_config, resolve_path
from evaluation import KEY, H_NAMES, load_data, prepare, health_matrix

CLUSTER_MAP = {"none": None, "A": "A_type_k20", "B": "B_type_region_k20", "C": "C_all_k20"}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="als")
    p.add_argument("--cand-type", default="lsh")
    p.add_argument("--mode", default="mix")
    p.add_argument("--lam", type=float, default=0.7)
    p.add_argument("--cluster", default="C", choices=list(CLUSTER_MAP))
    p.add_argument("--how", default="soft", choices=["hard", "soft"])
    p.add_argument("--gamma", type=float, default=0.6)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("-n", type=int, default=5, help="예시 리스트 수")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--id-col", default="recipe_idx")
    p.add_argument("--name-col", default="name")
    p.add_argument("--health", default="health_score.csv")
    p.add_argument("--clusters", default="recipe_clusters.csv")
    return p.parse_args()


def topk(score, elig, k):
    s = np.where(elig, score, -np.inf)
    order = np.argsort(-s, kind="stable")[:k]  # 동점은 cand_idx 오름차순(정렬된 위치)
    return [i for i in order if elig[i]]


def show(g, rows, names, tag):
    print(f"  [{tag}]")
    if not rows:
        print("    (추천 없음)")
    for i in rows:
        r = g.iloc[i]
        nm = names.get(int(r["cand_idx"]), f"recipe {int(r['cand_idx'])}")
        print(f"    {nm[:45]:45s} 취향={r['T']:.2f}  h1={r['h1_pct']:.2f} "
              f"h2={r['h2_pct']:.2f} h3={r['h3_pct']:.2f}")


def main(a):
    processed = resolve_path(load_config(), "processed_dir")
    cand, qh = load_data(processed, f"scores_{a.model}.csv", a.health, a.clusters)
    pool = prepare(cand)
    pool = pool[pool["cand_type"] == a.cand_type]

    rec = pd.read_csv(processed / "recipes.csv", usecols=[a.id_col, a.name_col])
    names = dict(zip(rec[a.id_col].astype(int), rec[a.name_col].astype(str)))

    pool = pool.sort_values(KEY + ["cand_idx"], kind="stable")
    keys = pool[KEY].drop_duplicates().merge(qh[KEY], on=KEY)  # query 건강값이 있는 리스트만
    sample = keys.sample(min(a.n, len(keys)), random_state=a.seed)
    sub = pool.merge(sample, on=KEY)
    cluster = CLUSTER_MAP[a.cluster]
    mode = a.mode if a.mode in H_NAMES + ["mix"] else None  # 그 외는 가중치를 직접 넣어 확장

    for key, g in sub.groupby(KEY, sort=False):
        g = g.dropna(subset=["T", *H_NAMES]).reset_index(drop=True)
        q = qh.set_index(KEY).loc[key]
        Hs = np.stack([g[h].to_numpy() for h in H_NAMES])
        S = (1 - a.lam) * g["T"].to_numpy() + a.lam * health_matrix(Hs, mode)
        elig = np.ones(len(g), bool)
        if cluster is not None:
            same = g[f"same_{cluster}"].to_numpy(bool)
            if a.how == "hard":
                elig = same
            else:
                S = S + a.gamma * same
        base = topk(g["T"].to_numpy(), np.ones(len(g), bool), a.k)
        new = topk(S, elig, a.k)

        qn = names.get(int(key[1]), f"recipe {int(key[1])}")
        print(f"\n■ user {key[0]} | 고른 레시피: {qn}  "
              f"(h1={q['h1_pct']:.2f} h2={q['h2_pct']:.2f} h3={q['h3_pct']:.2f})")
        show(g, base, names, "MF만")
        show(g, new, names, f"재순위화 mode={a.mode} λ={a.lam} cluster={a.cluster}/{a.how}")
        print(f"  겹침: {len(set(base) & set(new))}/{a.k}")


if __name__ == "__main__":
    main(parse_args())