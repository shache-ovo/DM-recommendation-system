# 최종 후보 선택

최종 선택은 matrix factorization의 취향 점수와 세 건강 percentile을 결합해 후보 top-k를 고른다.
평가와 예시는 `scripts/evaluation.py`, `scripts/test_example.py`로 실행한다.

## 점수 공식

각 후보의 취향 점수와 건강 점수를 다음과 같이 합친다.

```text
S = (1 - lambda) × T + lambda × H
lambda = 0.0 ~ 1.0
```

- `T`: 같은 `(user_idx, query_idx, cand_type)` 목록에서 계산한 MF 점수 percentile
- `H`: 선택한 건강 지표 또는 세 지표의 평균
- `lambda=0`: MF 우선
- `lambda=1`: 건강 지표 우선
- 동점은 정렬된 후보의 `cand_idx`가 작은 순으로 해결한다.

건강 모드는 다음을 지원한다.

| 모드 | 사용 지표 |
|---|---|
| `h1_pct` | 칼로리 순위 |
| `h2_pct` | 단백질 밀도 |
| `h3_pct` | 제한 영양소 밀도 |
| `mix` | 세 지표 균등 평균 |
| `wo_h1/wo_h2/wo_h3` | 하나를 제외한 두 지표 평균 |

## 군집 필터

`A_type_k20`, `B_type_region_k20`, `C_all_k20`을 후보와 원본 레시피의 군집 번호로 비교한다.

- hard: 원본과 같은 군집 후보만 남긴다.
- soft: 같은 군집에 작은 보너스 `gamma`를 준다.
- hard에서는 군집값이 `-1`인 후보와 원본 군집이 다른 후보가 제외된다.

현재 설정은 소프트 C 군집, `lambda=0.4`, `gamma=0.6`, top-5다.

```bash
python scripts/evaluation.py --score scores_als.csv
python scripts/test_example.py

# 설정 변경 가능
python scripts/test_example.py \
  --model als --cand-type lsh --mode mix \
  --lam 0.4 --cluster C --how soft --gamma 0.6 --k 5
```

평가는 LSH, 무작위, 인기도 후보를 각각 분리해 sweep한다.

## 평가 지표

- `taste_ret`: 추천 목록 평균 취향 percentile을 MF top-k 대비 비율로 나타낸 값
- `gain`: 추천 후보의 건강 percentile과 원본 레시피 percentile의 차이 평균
- `win`: 추천 후보가 원본보다 해당 지표에서 좋은 비율
- `win_all`: 세 지표 모두 원본보다 좋은 비율
- `coverage/full_rate`: 유효 후보가 있는 쿼리 비율과 top-k를 채운 쿼리 비율

개발 기준인 15,501개 쿼리에서 생성한 기본 결과는 `reranking_sweep.csv`다.

## 산출물

```text
reports/tables/evaluate/reranking_sweep.csv
reports/tables/evaluate/reranking_at_taste.csv
reports/tables/evaluate/reranking_best.csv
reports/figures/tradeoff_mode_lsh_gain_mean.png
reports/figures/tradeoff_cluster_lsh_gain_mean.png
```

## 예시

아래 예시는 LSH 후보를 사용한 랜덤 표본 다섯 건이다.

| 사용자 | Query 음식 | MF only | Mix | Mix+C/soft |
|---:|---|---|---|---|
| 2224 | amazing white trash puff balls | pepperoni chips | pepperoni chips | bacon and cheese cocktail swirls |
|  |  | hot pepper jelly and cream cheese dip | pizza surprise rolls | pepperoni and cheese crescent roll ups |
|  |  | pizza surprise rolls | bacon and cheese cocktail swirls | hot pepper jelly and cream cheese dip |
|  |  | bacon and cheese cocktail swirls | swiss chard and tomato frittata | cream cheese pickapeppa appetizer |
|  |  | creamy salsa dip | iranian chelo kabob | pepperoni chips |
| 5106 | kittencal s chicken crescent roll casserole | awesome bacon tomato dip | kittencal s baked potato salad casserole  or cold potato salad | crispy cheddar parmesan chicken breast |
|  |  | kittencal s baked potato salad casserole  or cold potato salad | cheesy potato hotpot | chicken zucchini casserole |
|  |  | potato casserole with corn flakes | awesome bacon tomato dip | kittencal s best juicy whole roasted chicken |
|  |  | the best one bowl hash brown potato casserole | the best one bowl hash brown potato casserole | kittencal s baked potato salad casserole  or cold potato salad |
|  |  | timberlodge s lumberjack hash browns | potato casserole with corn flakes | cheesy potato hotpot |
| 11118 | basil walnut pesto | brussels sprouts in garlic butter | brussels sprouts in garlic butter | cheese  pesto and sun dried tomato torta |
|  |  | jumbo shrimp parmesan | jumbo shrimp parmesan | speedy spinach pesto |
|  |  | hot buttered garlic noodles | hot buttered garlic noodles | brussels sprouts in garlic butter |
|  |  | garlic butter   cheese popcorn | garlic butter   cheese popcorn | jumbo shrimp parmesan |
|  |  | garlic spaghetti sauce | garlic spaghetti sauce | quick   simple pesto  classic pesto recipe  sauce |
| 12109 | chicken gyros for 2 | feta cheese and bacon stuffed chicken breasts | feta cheese and bacon stuffed chicken breasts | feta cheese and bacon stuffed chicken breasts |
|  |  | chicken souvlaki wrap | chicken gyros | garlic chicken zucchini stir fry |
|  |  | chicken gyros | garlic chicken zucchini stir fry | chicken souvlaki wrap |
|  |  | garlic chicken zucchini stir fry | chicken souvlaki wrap | grilled chicken  red onion  and mint kebabs |
|  |  | lemon garlic chicken and potatoes | grilled chicken  red onion  and mint kebabs | lemon garlic chicken and potatoes |
| 13071 | mexican stuffed shells  oamc | stove top tamale pie | black bean and chicken quesadillas | quick homemade chili con carne with beans |
|  |  | black bean and chicken quesadillas | macaroni chili   oamc | stove top tamale pie |
|  |  | quick homemade chili con carne with beans | coney island chili sauce for hot dogs | hamburger helper   beef taco   cheese copycat |
|  |  | macaroni chili   oamc | quick homemade chili con carne with beans | taco tater tots casserole |
|  |  | coney island chili sauce for hot dogs | stove top tamale pie | black bean and chicken quesadillas |

