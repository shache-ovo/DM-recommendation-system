# src/dmrec/data.py
import numpy as np
import pandas as pd

COLS = ["user_idx", "query_idx", "cand_idx", "is_pos", "cand_type",
        "jaccard", "neighbor_rank"]

def _encode(u, i, n_items):
    return np.asarray(u, dtype=np.int64) * n_items + np.asarray(i, dtype=np.int64)

def load_nonpositive(processed, users, items, query):
    npos = pd.read_csv(processed / "interactions_seen_non_positive.csv")
    npos = npos.merge(users, on="user_id").merge(items, on="recipe_id")

    if "date" in npos.columns and "date" in query.columns:
        npos["date"] = pd.to_datetime(npos["date"])
        cut = query[["user_idx", "date"]].rename(columns={"date": "cut"})
        cut["cut"] = pd.to_datetime(cut["cut"])
        npos = npos.merge(cut, on="user_idx", how="left")
        npos = npos[npos["cut"].isna() | (npos["date"] < npos["cut"])]
    else:
        print("[Warning] no date column; non-positive interactions are not time-filtered")

    return npos


def load_split(processed, split, users, items):
    """
    seen    : query 시점까지 사용자가 본 positive/non-positive 레시피
    all_pos : train/valid/test 전체 positive. 무작위/인기도 negative가
              실제 positive(미래 것 포함)를 뽑지 않도록 제외하는 데만 사용
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    def read(name):
        df = pd.read_csv(processed / f"interactions_{name}.csv")
        return df.merge(users, on="user_id").merge(items, on="recipe_id")

    train, valid, test = read("train"), read("valid"), read("test")
    if split == "val":
        fit, query = train, valid
    else:
        fit, query = pd.concat([train, valid], ignore_index=True), test

    nonpositive = load_nonpositive(processed, users, items, query)
    seen = (pd.concat([
        fit[["user_idx", "recipe_idx"]],
        nonpositive[["user_idx", "recipe_idx"]],
    ], ignore_index=True).drop_duplicates())
    
    all_pos = (pd.concat([train, valid, test])[["user_idx", "recipe_idx"]]
               .drop_duplicates())
    return fit, query, seen, all_pos


def _lsh_candidates(q, lsh, known_keys, n_items):
    nb = lsh[["recipe_idx", "neighbor_recipe_idx", "rank", "jaccard"]].rename(
        columns={"recipe_idx": "query_idx", "neighbor_recipe_idx": "cand_idx",
                 "rank": "neighbor_rank"})
    c = q.merge(nb, on="query_idx")
    c = c[c["cand_idx"] != c["query_idx"]]
    c = c[~np.isin(_encode(c["user_idx"], c["cand_idx"], n_items), known_keys)]
    return c


def _sample_negatives(q, known_keys, n_items, n, p, rng, oversample=1.5):
    m = int(np.ceil(n * oversample)) + 5
    size = len(q) * m
    draws = (rng.integers(0, n_items, size=size) if p is None
             else rng.choice(n_items, size=size, p=p))
    df = pd.DataFrame({
        "user_idx": np.repeat(q["user_idx"].to_numpy(), m),
        "query_idx": np.repeat(q["query_idx"].to_numpy(), m),
        "cand_idx": draws,
    })
    keep = ~np.isin(_encode(df["user_idx"], df["cand_idx"], n_items), known_keys)
    df = df[keep & (df["cand_idx"] != df["query_idx"])]
    df = df.drop_duplicates(["user_idx", "query_idx", "cand_idx"])
    df = df[df.groupby(["user_idx", "query_idx"]).cumcount() < n]
    return df


def build_candidates(query, lsh, seen, all_pos, fit, n_items,
                     n_neg=20, pop_exp=0.75, seed=0):
    """lsh / rand / pop 세 negative 집합을 모두 쿼리당 정확히 n_neg개로 맞춘다.
    하나라도 n_neg개를 못 채운 쿼리는 세 집합 모두에서 제외 (공통 쿼리 집합)."""
    if n_neg < 1:
        raise ValueError("n_neg must be at least 1")

    rng = np.random.default_rng(seed)
    q = (query[["user_idx", "recipe_idx"]]
         .rename(columns={"recipe_idx": "query_idx"}).drop_duplicates())

    pop = np.bincount(fit["recipe_idx"], minlength=n_items).astype(np.float64)
    p = pop ** pop_exp
    if p.sum() == 0:
        raise ValueError("Cannot sample popularity negatives from an empty fit set")
    p /= p.sum()
    known_keys = np.unique(np.concatenate([
        _encode(all_pos["user_idx"], all_pos["recipe_idx"], n_items),
        _encode(seen["user_idx"], seen["recipe_idx"], n_items),
    ]))
    key = ["user_idx", "query_idx"]

    # lsh: 이웃 순위 상위 n_neg개
    lsh_c = _lsh_candidates(q, lsh, known_keys, n_items)
    lsh_c = lsh_c.sort_values(key + ["neighbor_rank"])
    lsh_c = lsh_c[lsh_c.groupby(key).cumcount() < n_neg].assign(is_pos=0, cand_type="lsh")

    # rand / pop: 같은 개수로 샘플링
    rnd = _sample_negatives(q, known_keys, n_items, n_neg, None, rng).assign(
        is_pos=0, cand_type="rand", neighbor_rank=np.nan, jaccard=np.nan)
    pp = _sample_negatives(q, known_keys, n_items, n_neg, p, rng).assign(
        is_pos=0, cand_type="pop", neighbor_rank=np.nan, jaccard=np.nan)

    # 세 집합 모두 n_neg개가 있는 쿼리만 남김
    ok = None
    for part in (lsh_c, rnd, pp):
        full = part.groupby(key).size().eq(n_neg)
        full = full[full].index
        ok = full if ok is None else ok.intersection(full)
    if ok is None or len(ok) == 0:
        raise ValueError(
            f"No queries have {n_neg} eligible negatives in every candidate set; "
            "check LSH coverage and neighbors_top_n"
        )

    qi = pd.MultiIndex.from_frame(q[key])
    q = q[qi.isin(ok)]
    parts = []
    for part in (lsh_c, rnd, pp):
        parts.append(part[pd.MultiIndex.from_frame(part[key]).isin(ok)])

    pos = q.assign(cand_idx=q["query_idx"], is_pos=1, cand_type="pos",
                   neighbor_rank=0, jaccard=1.0)
    cand = pd.concat([pos] + parts, ignore_index=True)
    print(f"공통 쿼리 {len(q):,}개 (전체 {len(qi):,}), 쿼리당 negative {n_neg}개 x 3종")
    return cand[COLS]