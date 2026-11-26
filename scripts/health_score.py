"""
H1: calories rank (serving g에 dependent)
H2: 단백질 밀도 (g/100 kcal)
H3: NRF9.3의 LIM3 유사 지표 (100 kcal 기준, 전체 당 사용)

"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dmrec.config import load_config, resolve_path


# FDA 2000 kcal 기준 일일 권장량(DV), 기준(g)
DV = {"fat": 78.0, "sugar": 50.0, "sodium": 2.3,
      "protein": 50.0, "satfat": 20.0, "carb": 275.0}
CANDIDATE_TYPES = ("lsh", "rand", "pop")

def parse_args():
    p = argparse.ArgumentParser(description="건강지표 추가")
    p.add_argument("--input", "-i", type=str, default="scores_als.csv")
    return p.parse_args()


def h1_calories_rank(nutrition: Iterable[object] | pd.Series) -> pd.Series:
    calories = pd.to_numeric(nutrition["calories"], errors="coerce")
    return calories.rank(method="average", ascending=True)

def h1_percentile(nutrition: Iterable[object] | pd.Series) -> pd.Series:
    calories = pd.to_numeric(nutrition["calories"], errors="coerce")
    pct = calories.rank(method="average", ascending=True, pct=True)
    return (1.0 - pct) * 100.0


def h2_protein_density(nutrition: pd.DataFrame) -> pd.Series:
    """100 kcal당 단백질 밀도"""
    calories = pd.to_numeric(nutrition["calories"], errors="coerce")
    protein_pdv = pd.to_numeric(nutrition["protein_pdv"], errors="coerce")
    protein_g = DV["protein"] * (protein_pdv / 100.0)
    return (protein_g * 100.0 / calories).where(calories > 0)

def h2_percentile(nutrition: pd.DataFrame) -> pd.Series:
    density = h2_protein_density(nutrition)
    return density.rank(method="average", ascending=True, pct=True) * 100.0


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

def h3_percentile(nutrition: pd.DataFrame) -> pd.Series:
    lim = h3_lim_score(nutrition)
    return (1.0 - lim.rank(method="average", ascending=True, pct=True)) * 100.0


def main(args: argparse) -> int:
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    
    recipes = pd.read_csv(processed / "recipes.csv", 
                          usecols=["recipe_idx","calories","total_fat","sugar",
                                   "sodium","protein","saturated_fat","carbohydrates"])
    recipes = recipes.rename(columns={
        "total_fat": "fat_pdv",
        "sugar": "sugar_pdv",
        "sodium": "sodium_pdv",
        "protein": "protein_pdv",
        "saturated_fat": "satfat_pdv",
        "carbohydrates": "carb_pdv",
    })
    
    neighbors = pd.read_csv(processed / "MF" / args.input, usecols=["cand_idx", "cand_type"])
    neighbors = neighbors.rename(columns={"cand_idx": "recipe_idx"})
    
    cand = recipes.merge(neighbors, on="recipe_idx").drop_duplicates(
        subset=["recipe_idx", "cand_type"]
    )

    scored = cand[["recipe_idx", "cand_type"]].copy()
    for _, group in cand.groupby("cand_type", sort=False):
        idx = group.index
        scored.loc[idx, "h1_calories_rank"] =   h1_calories_rank(group)
        scored.loc[idx, "h1_percentile"] =      h1_percentile(group)
        scored.loc[idx, "h2_protein_density"] = h2_protein_density(group)
        scored.loc[idx, "h2_percentile"] =      h2_percentile(group)
        scored.loc[idx, "h3_lim_score"] =       h3_lim_score(group)
        scored.loc[idx, "h3_percentile"] =      h3_percentile(group)
    
    scored = scored.sort_values(
        ["cand_type", "recipe_idx"],
        ascending=[True, True],
    )
    
    eval_path = processed / "evaluate"
    eval_path.mkdir(parents=True, exist_ok=True)
    scored.to_csv(eval_path / "health_score.csv", index=False)


if __name__ == "__main__":
    main(parse_args())

