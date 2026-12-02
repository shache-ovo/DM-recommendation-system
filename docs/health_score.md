# 건강 지표 점수

`health_score.py`는 MF 후보에 영양 지표를 붙여 최종 재순위화에서 사용할 수 있게 한다.
각 지표는 후보가 속한 `(user_idx, query_idx, cand_type)` 목록 안에서 percentile로 비교한다.

## 지표

| 지표 | 의미 | 계산 |
|---|---|---|
| `h1_pct` | 칼로리가 낮을수록 좋음 | 목록 안 칼로리 순위의 낮은 순위를 1에 가깝게 변환 |
| `h2_pct` | 단백질 밀도가 높을수록 좋음 | 100 kcal당 단백질(g), 목록 안 순위 percentile |
| `h3_pct` | 제한 영양소 밀도가 낮을수록 좋음 | 포화지방, 당, 나트륨의 100 kcal당 평균 `%DV`가 낮은 순위 percentile |

h2, h3는 NRF9.3 지표를 참고했다. NRF9.3은 9가지 권장 영양소와 3가지 제한 영양소를 합산한 점수다. 
프로젝트에서는 데이터에 존재하는 단백질을 권장 영양소로, 포화지방, 총 당, 나트륨만 제한 영양소로 사용했다.

단백질 밀도와 제한 영양소 지표는 다음과 같이 계산한다.

```text
H2 = (50 g × protein_pdv / 100) × 100 / calories
H3 = 평균(satfat_pdv, sugar_pdv, sodium_pdv) × 100 / calories
```

`50 g`, `20 g`, `78 g`, `50 g`, `2.3 g`, `275 g`는 각각 FDA 2000 kcal 기준 단백질, 포화지방, 지방, 당, 나트륨, 탄수화물 일일 권장량이다.
칼로리가 0이거나 영양값이 없는 행은 해당 밀도 지표를 계산할 수 없으므로 제외한다.

H2 순위는 높을수록 높은 지표이고, H1/H3는 낮은 값일수록 유리하도록 percentile을 뒤집는다.
따라서 세 지표의 생성값은 모두 높을수록 좋은 점수다.

## 실행

기본 입력은 `data/processed/MF/scores_als.csv`다.

```bash
python scripts/health_score.py
python scripts/health_score.py --input scores_svd.csv
```

출력은 `data/processed/evaluate/health_score.csv`다.
출력에는 후보와 원본 레시피의 지표값 및 실제값을 제거한 열을 포함한다.

## Limitations

- NRF9.3의 LIM3은 첨가당을 기준으로 한다. 레시피 데이터에 존재하는 총 당을 사용했다.
- percentile은 각 후보 목록 내부에서 계산되므로 데이터셋 절대 영양 점수가 아니다.
- 현재 레시피 데이터는 1회 제공량이 존재하지 않는다. 따라서 실제 상황과 칼로리 지표의 해석이 달라질 수 있다.