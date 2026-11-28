"""
H1: calories rank (serving g에 dependent)
H2: 단백질 밀도 (g/100 kcal)
H3: NRF9.3의 LIM3 유사 지표 (100 kcal 기준, 전체 당 사용)

"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path


# FDA 2000 kcal 기준 일일 권장량(DV), 기준(g)
DV = {"fat": 78.0, "sugar": 50.0, "sodium": 2.3,
      "protein": 50.0, "satfat": 20.0, "carb": 275.0}
CANDIDATE_TYPES = ("lsh", "rand", "pop")
LIST_KEYS = ["user_idx", "query_idx", "cand_type"]

def parse_args():
    p = argparse.ArgumentParser(description="건강지표 추가")
    p.add_argument("--input", "-i", type=str, default="scores_als.csv")
    return p.parse_args()

def h2_protein_density(nutrition: pd.DataFrame) -> pd.Series:
    """100 kcal당 단백질 밀도"""
    calories = pd.to_numeric(nutrition["calories"], errors="coerce")
    protein_pdv = pd.to_numeric(nutrition["protein_pdv"], errors="coerce")
    protein_g = DV["protein"] * (protein_pdv / 100.0)
    return (protein_g * 100.0 / calories).where(calories > 0)

def h3_lim_score(nutrition: pd.DataFrame) -> pd.Series:
    """
    100 kcal당 제한 영양소(포화지방, 당, 나트륨) 밀도, 평균 %DV
    recipes에 첨가 당이 없어 전체 당을 사용한다.
    """
    calories = pd.to_numeric(nutrition["calories"], errors="coerce")
    satfat = pd.to_numeric(nutrition["satfat_pdv"], errors="coerce")
    sugar = pd.to_numeric(nutrition["sugar_pdv"], errors="coerce")
    sodium = pd.to_numeric(nutrition["sodium_pdv"], errors="coerce")
    
    pdv_per_100kcal = pd.concat([satfat, sugar, sodium], axis=1).mul(
        100.0 / calories, axis=0
    )
    return pdv_per_100kcal.mean(axis=1, skipna=False).where(calories > 0)


def score_health(cand: pd.DataFrame) -> pd.DataFrame:
    grouped = cand.groupby(LIST_KEYS, sort=False)
    scored = cand.copy()
    
    calories = pd.to_numeric(cand["calories"], errors="coerce")
    h1_rank = (calories.groupby([cand[key] for key in LIST_KEYS])
                        .rank( method="average", ascending=True))
    h1_pct_rank = (calories.groupby([cand[key] for key in LIST_KEYS])
                            .rank( method="average", ascending=True, pct=True))
    scored["h1_calories_rank"] = h1_rank
    scored["h1_percentile"] = (1.0 - h1_pct_rank) * 100.0

    cand["h2_protein_density"] = h2_protein_density(cand)
    cand["h3_lim_score"] = h3_lim_score(cand)
    
    grouped = cand.groupby(LIST_KEYS, sort=False)
    scored["h2_protein_density"] = cand["h2_protein_density"]
    scored["h2_percentile"] = grouped["h2_protein_density"].rank(
        method="average", ascending=True, pct=True
    ) * 100.0
    scored["h3_lim_score"] = cand["h3_lim_score"]
    h3_pct_rank = grouped["h3_lim_score"].rank(
        method="average", ascending=True, pct=True
    )
    scored["h3_percentile"] = (1.0 - h3_pct_rank) * 100.0
    
    scored = scored.drop(columns=["fat_pdv","sugar_pdv","sodium_pdv","protein_pdv","satfat_pdv","carb_pdv"])
    
    return scored.sort_values(
        ["cand_type", "user_idx", "query_idx", "cand_idx"],
        ascending=True,
    )

def main(args: argparse) -> int:
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    
    recipes = pd.read_csv(processed / "recipes.csv", 
                          usecols=["recipe_idx","calories","total_fat","sugar",
                                   "sodium","protein","saturated_fat","carbohydrates"])
    recipes = recipes.rename(columns={
        "recipe_idx": "cand_idx",
        "total_fat": "fat_pdv",
        "sugar": "sugar_pdv",
        "sodium": "sodium_pdv",
        "protein": "protein_pdv",
        "saturated_fat": "satfat_pdv",
        "carbohydrates": "carb_pdv",
    })
    
    cand = pd.read_csv(
        processed / "MF" / args.input,
        usecols=["user_idx", "query_idx", "cand_idx", "cand_type"],
    )
    
    positive = cand.loc[cand["cand_type"] == "pos"]
    negatives = cand.loc[cand["cand_type"].isin(CANDIDATE_TYPES)]
    positive_by_type = [
        positive.assign(cand_type=candidate_type)
        for candidate_type in CANDIDATE_TYPES
    ]
    cand = pd.concat([negatives, *positive_by_type], ignore_index=True)

    cand = cand.merge(recipes, on="cand_idx")
    
    scored = score_health(cand)
    
    eval_path = processed / "evaluate"
    eval_path.mkdir(parents=True, exist_ok=True)
    scored.to_csv(eval_path / "health_score.csv", index=False)


if __name__ == "__main__":
    main(parse_args())

