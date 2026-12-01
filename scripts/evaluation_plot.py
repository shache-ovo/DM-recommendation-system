"""reranking 평가 결과(reranking_sweep.csv)를 그림 3종으로 변환한다.

  A (mode)    : x=취향 유지율, y=건강 개선, 선=건강 mode        (cluster 고정)
  B (cluster) : x=취향 유지율, y=건강 개선, 선=cluster 설정      (mode 고정)
  C (effect)  : x=건강 개선,   y=추천이 원본과 같은 군집인 비율, 선=cluster 설정

숫자는 λ (0=MF only, 1=건강만). A/B 는 오른쪽 위, C 는 오른쪽 위가 좋다.
C 에서 필터에 쓴 군집 기준의 y 는 정의상 1 이므로, 필터에 쓰지 않은 기준과 none 을 비교한다.
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
tables = REPO_ROOT / "reports" / "tables" / "evaluate"

from dmrec.config import load_config, resolve_path

LABEL_LAMS = (0.0, 0.5, 1.0)  # 점 옆에 λ 값을 표시할 지점
SAME_COLS = {"A (type, coarse)": "same_A_type_k20",
             "C (all, fine)": "same_C_all_k20"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", type=Path, default=Path("reranking_sweep.csv"))
    p.add_argument("--figs", nargs="+", default=["mode", "cluster"])
    p.add_argument("--cand-type", default="lsh")
    p.add_argument("--y", default="gain_mean", help="A/B 의 y축: gain_mean, win_all, gain_held 등")
    p.add_argument("--cluster", default="none", help="그림 A 에서 고정할 cluster 설정")
    p.add_argument("--mode", default="mix", help="그림 B, C 에서 고정할 건강 mode")
    p.add_argument("--model", default=None, help="그림 C 의 모델 (기본: 첫 번째 모델)")
    return p.parse_args()


def _annotate(ax, g, xcol, ycol):
    for _, r in g[g["lam"].round(2).isin(LABEL_LAMS)].iterrows():
        ax.annotate(f"{r['lam']:.1f}", (r[xcol], r[ycol]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")


def draw(res, vary, fixed_col, fixed_val, y, cand_type, fname):
    """그림 A/B: vary 열의 값마다 선 하나. fixed_col=fixed_val 로 고정한다."""
    sel = res[(res["cand_type"] == cand_type) & (res[fixed_col] == fixed_val)]
    if sel.empty:
        raise ValueError(f"조건에 맞는 행이 없다: cand_type={cand_type}, {fixed_col}={fixed_val}")
    models = list(sel["model"].unique())
    levels = list(sel[vary].unique())
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.2),
                             sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for i, lv in enumerate(levels):
            g = sel[(sel["model"] == model) & (sel[vary] == lv)].sort_values("lam")
            ax.plot(g["taste_ret"], g[y], color=cmap(i), marker="o", ms=3, label=str(lv))
            _annotate(ax, g, "taste_ret", y)
        ax.set_title(model)
        ax.set_xlabel("taste retention (1 = MF top-k)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(y)
    axes[0][-1].legend(title=vary, fontsize=8)
    fig.suptitle(f"{cand_type} | {fixed_col} = {fixed_val}  (λ)")
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)

def main(args):
    config = load_config()
    figures = resolve_path(config, "figures_dir")
    figures.mkdir(parents=True, exist_ok=True)
    path = args.input if args.input.is_absolute() else tables / args.input
    res = pd.read_csv(path)

    ct = args.cand_type
    if "mode" in args.figs:
        f = figures / f"tradeoff_mode_{ct}_{args.y}.png"
        draw(res, "mode", "cluster", args.cluster, args.y, ct, f)
        print(f"저장: {f}")
    if "cluster" in args.figs:
        f = figures / f"tradeoff_cluster_{ct}_{args.y}.png"
        draw(res, "cluster", "mode", args.mode, args.y, ct, f)
        print(f"저장: {f}")


if __name__ == "__main__":
    main(parse_args())