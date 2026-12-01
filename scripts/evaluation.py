"""
취향(MF) + 건강지표(h1~h3 percentile) + clustering reranking sweep.

점수:  S = (1-λ)·T + λ·H     (T: 리스트 내 취향 percentile, H: 건강 percentile)

mode (H 를 만드는 방법)
  h1_pct / h2_pct / h3_pct : 단일 지표
  mix                      : 세 지표 균등 평균
  wo_h1 / wo_h2 / wo_h3    : 한 지표를 뺀 mix  -> 빠진 지표의 gain 이 held-out 결과

주요 출력 열
  taste_ret  : 취향 유지율 (rec 평균 T / MF top-k 평균 T)
  gain_*     : 추천 항목의 건강 percentile - 사용자가 고른 레시피의 percentile
  win_*      : 추천 항목 중 원본보다 좋은 비율
  win_all    : 세 지표가 모두 원본보다 좋은 추천 비율
  gain_min   : 세 지표 중 가장 나쁜 gain (>0 이면 어느 지표도 나빠지지 않음)
  gain_held / win_held : 최적화에 쓰지 않은 지표만의 평균 (mix 는 NaN)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path

KEY = ["user_idx", "query_idx", "cand_type"]
H_NAMES = ["h1_pct", "h2_pct", "h3_pct"]
CLUSTERS = ["A_type_k20", "B_type_region_k20", "C_all_k20"]
CAND_TYPES = ["lsh", "rand", "pop"]
LAMBDAS = np.round(np.arange(0, 1.01, 0.1), 2)
K = 5

# mode 이름 -> health_matrix 에 넘길 값
MODES = {
    "h1_pct": "h1_pct",
    "h2_pct": "h2_pct",
    "h3_pct": "h3_pct",
    "mix": "mix",
    "wo_h1": (0, 1, 1),
    "wo_h2": (1, 0, 1),
    "wo_h3": (1, 1, 0),
}
# mode 가 최적화에 쓰는 지표 (나머지가 held-out)
OPT = {
    "h1_pct": ["h1_pct"],
    "h2_pct": ["h2_pct"],
    "h3_pct": ["h3_pct"],
    "mix": H_NAMES,
    "wo_h1": ["h2_pct", "h3_pct"],
    "wo_h2": ["h1_pct", "h3_pct"],
    "wo_h3": ["h1_pct", "h2_pct"],
}
DEFAULT_CL = [
    ("none", None, None),
    ("A", "A_type_k20", "hard"),
    ("B", "B_type_region_k20", "hard"),
    ("C", "C_all_k20", "hard"),
    ("C+soft", "C_all_k20", "soft"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--score", "-s", nargs="+", default=["scores_als.csv", "scores_svd.csv"])
    p.add_argument("--health", default="health_score.csv")
    p.add_argument("--clusters", default="recipe_clusters.csv")
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--gamma", type=float, default=0.4, help="soft 군집 보너스")
    p.add_argument("--min-taste", type=float, default=0.6)
    p.add_argument("--max-zero", type=float, default=0.2,
                   help="추천이 0개인 리스트 비율 상한 (선택 시)")
    p.add_argument("--select-y", default="win_all")
    p.add_argument("--select-type", default="lsh", choices=["lsh", "rand", "pop", "all"],)
    p.add_argument("--report-taste", type=float, default=0.7)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def prepare(cand, score_col="score"):
    """query 행을 제외한 추천 대상 pool 을 만들고 리스트 내 취향 percentile T 를 계산."""
    is_query = cand["cand_idx"].eq(cand["query_idx"])
    pool = cand.loc[~is_query].copy()
    pool["T"] = pool.groupby(KEY, sort=False, dropna=False)[score_col].rank(
        method="average", pct=True)
    return pool


def lists_with_min_same(pool: pd.DataFrame, cluster: str, k: int) -> pd.MultiIndex:
    """같은 군집 후보가 k개 이상인 리스트 (설정 간 공통 표본)."""
    col = f"same_{cluster}"
    counts = pool.groupby(KEY, sort=False, dropna=False)[col].sum()
    return counts[counts >= k].index


def build_batch(pool, query_health, k):
    """리스트를 (n_lists * L) 행렬로 패딩해 sweep 을 벡터화한다.
    같은 리스트·같은 점수면 cand_idx 가 작은 후보가 먼저 뽑히도록 정렬해 tie 를 고정한다."""
    d = pool
    if d.empty:
        return None
    d = d.sort_values(KEY + ["cand_idx"], kind="stable").reset_index(drop=True)
    grp = d.groupby(KEY, sort=False, dropna=False)
    gid = grp.ngroup().to_numpy()
    pos = grp.cumcount().to_numpy()
    n, L = int(gid.max()) + 1, int(pos.max()) + 1

    def mat(values, fill, dtype):
        m = np.full((n, L), fill, dtype=dtype)
        m[gid, pos] = np.asarray(values, dtype=dtype)
        return m

    T = mat(d["T"], np.nan, float)
    Hs = np.stack([mat(d[h], np.nan, float) for h in H_NAMES])
    valid = mat(np.ones(len(d), bool), False, bool)
    valid &= np.isfinite(T) & np.isfinite(Hs).all(axis=0)
    same = {c: mat(d[f"same_{c}"].fillna(False), False, bool)
            for c in CLUSTERS if f"same_{c}" in d.columns}

    first = ~d.duplicated(KEY)
    lists_df = d.loc[first, KEY].reset_index(drop=True)
    qH = lists_df.merge(query_health, on=KEY, how="left")[H_NAMES].to_numpy(float)

    ok = np.isfinite(qH).all(axis=1) & valid.any(axis=1)
    diag = {"lists": n, "dropped_no_query_health": int((~np.isfinite(qH).all(axis=1)).sum()),
            "dropped_empty": int((~valid.any(axis=1)).sum())}
    if not ok.all():
        T, Hs, valid, qH = T[ok], Hs[:, ok], valid[ok], qH[ok]
        same = {c: m[ok] for c, m in same.items()}
    if len(T) == 0:
        return None

    base = _topk_mask(T, valid, k)
    base_T = np.where(base, T, 0).sum(1) / np.maximum(base.sum(1), 1)
    return {"T": T, "Hs": Hs, "qH": qH, "valid": valid, "same": same,
            "base": base, "base_T": base_T, "diag": diag}


def _topk_mask(score, elig, k):
    """행마다 elig 인 항목 중 score 상위 k개의 mask. tie 는 열 위치(=cand_idx 오름차순) 우선."""
    neg = np.where(elig, -score, np.inf)
    idx = np.argsort(neg, axis=1, kind="stable")[:, :k]
    mask = np.zeros(elig.shape, dtype=bool)
    np.put_along_axis(mask, idx, np.take_along_axis(elig, idx, axis=1), axis=1)
    return mask


def health_matrix(Hs, mode):
    """'h1_pct'|'h2_pct'|'h3_pct' 단일, 'mix' 균등 평균, 또는 길이 3 가중치."""
    if isinstance(mode, str) and mode in H_NAMES:
        return Hs[H_NAMES.index(mode)]
    w = np.ones(3) if (isinstance(mode, str) and mode == "mix") else np.asarray(mode, float)
    if w.size != 3 or w.sum() == 0:
        raise ValueError("health mode는 h1_pct/h2_pct/h3_pct, mix 또는 길이 3 가중치여야 한다")
    return np.tensordot(w / w.sum(), Hs, axes=1)


def evaluate(batch, mode, lam, cluster=None, how="hard", gamma=0.3, k=K):
    T, Hs, qH, valid = batch["T"], batch["Hs"], batch["qH"], batch["valid"]
    n_lists = len(T)

    S = np.round((1 - lam) * T + lam * health_matrix(Hs, mode), 12)
    elig = valid
    if cluster is not None:
        same = batch["same"][cluster]
        if how == "hard":
            elig = valid & same
        else:        # how == "soft"
            S = np.round(S + gamma * same, 12)

    rec = _topk_mask(S, elig, k)

    n_rec = rec.sum(1)
    has = n_rec > 0
    denom = np.maximum(n_rec, 1)

    def avg(per_list):
        return float(per_list[has].mean()) if has.any() else np.nan

    rec_T = np.where(rec, T, 0).sum(1) / denom
    base_T = batch["base_T"]
    res = {
        "taste_ret": avg(np.where(base_T > 0, rec_T / np.where(base_T > 0, base_T, 1), np.nan)),
        "overlap": avg((rec & batch["base"]).sum(1) / denom),
        "coverage": float(has.sum() / n_lists),
        "full_rate": float((n_rec >= k).sum() / n_lists),
        "n_lists": n_lists,
    }
    diffs = Hs - qH.T[:, :, None]
    for j, h in enumerate(H_NAMES):
        res[f"gain_{h}"] = avg(np.where(rec, diffs[j], 0).sum(1) / denom)
        res[f"win_{h}"] = avg((rec & (diffs[j] > 0)).sum(1) / denom)
    res["gain_mean"] = float(np.mean([res[f"gain_{h}"] for h in H_NAMES]))
    res["win_mean"] = float(np.mean([res[f"win_{h}"] for h in H_NAMES]))
    res["gain_min"] = float(np.min([res[f"gain_{h}"] for h in H_NAMES]))
    res["win_all"] = avg((rec & (diffs > 0).all(axis=0)).sum(1) / denom)
    for c in CLUSTERS:
        res[f"same_{c}"] = (avg((rec & batch["same"][c]).sum(1) / denom)
                            if c in batch["same"] else np.nan)
    return res


def held_out(r, mode_name):
    """최적화에 쓰지 않은 지표만의 gain/win 평균. 빠진 지표가 없으면(mix) NaN."""
    held = [h for h in H_NAMES if h not in OPT[mode_name]]
    if not held:
        return {"gain_held": np.nan, "win_held": np.nan}
    return {"gain_held": float(np.mean([r[f"gain_{h}"] for h in held])),
            "win_held": float(np.mean([r[f"win_{h}"] for h in held]))}


def sweep(cand, query_health, model, score_col="score",
          cand_types=("lsh", "rand", "pop"),
          modes=MODES,
          cl_settings=DEFAULT_CL, lambdas=LAMBDAS, k=K, gamma=0.3):
    pool_all = prepare(cand, score_col)
    rows = []
    for cand_type in cand_types:
        pool = pool_all[pool_all["cand_type"] == cand_type]
        if pool.empty:
            warnings.warn(f"cand_type={cand_type}: 후보가 없어 건너뜀")
            continue
        batch = build_batch(pool, query_health, k)
        if batch is None:
            warnings.warn(f"cand_type={cand_type}: 평가 가능한 리스트가 없어 건너뜀")
            continue
        for name, cluster, how in cl_settings:
            if cluster is not None and cluster not in batch["same"]:
                warnings.warn(f"군집 열 없음, 건너뜀: {cluster}")
                continue
            for mname, mode in modes.items():
                for lam in lambdas:
                    r = evaluate(batch, mode, lam, cluster, how or "hard", gamma, k)
                    r.update(held_out(r, mname))
                    r.update(model=model, cand_type=cand_type, cluster=name,
                             mode=mname, lam=lam)
                    rows.append(r)
    if not rows:
        raise ValueError("결과 행이 없다")
    return pd.DataFrame(rows)


def pick_setting(res: pd.DataFrame, min_taste=0.8, max_zero=0.05, y="win_all"):
    """모델·cand_type·cluster 별로 [취향 유지, 채움, 어느 지표도 악화 없음(gain_min>0)]
    조건을 만족하는 설정 중 y 최대."""
    ok = res[(res["taste_ret"] >= min_taste) & ((1 - res["coverage"]) <= max_zero)
             & (res["gain_min"] > 0)].dropna(subset=[y])
    if ok.empty:
        return ok
    return ok.loc[ok.groupby(["model", "cand_type", "cluster"], sort=False)[y].idxmax()]


def at_taste(res: pd.DataFrame, target=0.9):
    """mode 를 같은 취향 수준에서 비교: taste_ret >= target 을 만족하는 가장 큰 λ 지점."""
    ok = res[res["taste_ret"] >= target]
    if ok.empty:
        return ok
    idx = ok.groupby(["model", "cand_type", "cluster", "mode"], sort=False)["lam"].idxmax()
    return ok.loc[idx]


def load_data(processed, score_name, health_name, cluster_name):
    score = pd.read_csv(processed / "MF" / score_name,
                        usecols=sorted({*KEY, "cand_idx", "score"}))
    health = pd.read_csv(processed / "evaluate" / health_name,
                         usecols=sorted({*KEY, "cand_idx", *H_NAMES}))
    clusters = pd.read_csv(processed / "kmeans" / cluster_name,
                           usecols=["recipe_idx", *CLUSTERS])

    n_dup = score.duplicated([*KEY, "cand_idx"]).sum()
    if n_dup:
        raise ValueError(f"{score_name}: (리스트, cand_idx) 중복 {n_dup}행")

    merged = score.merge(health, on=[*KEY, "cand_idx"], how="left", validate="many_to_one")
    nan_rate = merged[H_NAMES].isna().any(axis=1).mean()
    if nan_rate > 0:
        warnings.warn(f"{score_name}: health score 가 없는 행 {nan_rate:.2%} (해당 후보는 제외됨)")

    query_health = (
        health.loc[health["cand_idx"].eq(health["query_idx"]), [*KEY, *H_NAMES]]
        .drop_duplicates(KEY, keep="first")
    )

    merged = merged.merge(clusters.rename(columns={"recipe_idx": "cand_idx"}),
                          on="cand_idx", how="left", validate="many_to_one")
    lookup = clusters.set_index("recipe_idx")
    for c in CLUSTERS:
        merged[f"same_{c}"] = merged[c].eq(merged["query_idx"].map(lookup[c]))
    return merged, query_health


def main(args):
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    out = args.output or (REPO_ROOT / "reports" / "tables" / "evaluate")
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for score_name in args.score:
        model = Path(score_name).stem
        model = model[len("scores_"):] if model.startswith("scores_") else model
        cand, query_health = load_data(processed, Path(score_name).name,
                                       args.health, args.clusters)
        results.append(sweep(cand, query_health, model,
                             cand_types=tuple(CAND_TYPES), k=args.k,
                             gamma=args.gamma))
        del cand
    res = pd.concat(results, ignore_index=True)
    res.to_csv(out / "reranking_sweep.csv", index=False)

    # 같은 취향 수준에서의 mode 비교표 (in-sample / held-out 확인용)
    at_taste(res, args.report_taste).to_csv(out / "reranking_at_taste.csv", index=False)

    sel = res if args.select_type == "all" else res[res["cand_type"] == args.select_type]
    selected = pick_setting(sel, min_taste=args.min_taste, max_zero=args.max_zero,
                            y=args.select_y)
    if selected.empty:
        warnings.warn("선택 조건(taste/zero/gain_min>0)을 만족하는 설정이 없다. "
                      "--min-taste 를 낮추거나 sweep 결과를 확인할 것")
    selected.to_csv(out / "reranking_best.csv", index=False)
    (out / "reranking_best.json").write_text(
        json.dumps(selected.astype(object).where(selected.notna(), None)
                   .to_dict(orient="records"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"saved -> {out}")
    
    s = res[(res.cand_type == "lsh") & (res["mode"] == "mix")
            & (res.model == "als") & (res.lam == 0.5)]
    print(s[["cluster", "taste_ret", "gain_mean", "full_rate",
            "same_A_type_k20", "same_B_type_region_k20", "same_C_all_k20"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main(parse_args())