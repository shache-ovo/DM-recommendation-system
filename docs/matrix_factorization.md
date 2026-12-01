# Matrix factorization

Matrix factorization은 사용자의 과거 positive 상호작용을 잠재 요인으로 학습하고,
LSH가 만든 후보 레시피의 취향 점수를 계산한다.
이 단계의 산출물은 최종 추천 점수 또는 건강 지표와 합치기 전에 사용자·레시피 쌍의 순위 점수를 만든다.


```bash
python3 scripts/mf_als.py
python3 scripts/mf_svd.py
python3 scripts/mf_svd.py --npos

python3 scripts/mf_eval.py --score scores_als.csv
python3 scripts/mf_eval.py --score scores_svd.csv
python3 scripts/mf_eval.py --score scores_svd_npos.csv

python3 scripts/mf_plot.py
```

최종 test에는 각 모델에 `--split test`를 사용한다.

## 1. 입력과 후보 생성

이미 본 레시피는 추천 후보와 negative에서 제외한다.
이 목록에는 train의 positive 기록과 [`interactions_seen_non_positive.csv`](/data/processed/interactions_seen_non_positive.csv)의 평점 0~3 기록을 합친다.
positive이 아니더라도 사용자가 이미 본 레시피이므로 재추천하지 않는다.

각 사용자마다 기준 레시피는 validation 또는 test의 정답 레시피다.
그 레시피의 상위 20개 LSH 이웃에서 query 시점까지 본 레시피와 다른 positive 정답을 제외한다.
LSH에서 negative 15개를 확보할 수 있는 질의만 남기고, 같은 질의마다 LSH·균등 무작위·인기도
샘플을 각각 15개씩 만든다. 실제 정답 레시피는 각 후보 집합에 positive 하나로 추가한다.

```text
positive 후보 = 해당 사용자의 validation/test 정답 레시피
negative 후보 = LSH 이웃, 균등 무작위, 인기도 샘플 각각 15개
제외 대상 = query 시점까지 본 레시피 + train/validation/test의 다른 positive
```

현재 `data/processed` 입력으로 후보를 생성하면 다음과 같다.

| 항목 | 값 |
|---|---:|
| 사용자-질의 쌍 | 15,501 |
| 후보 행 | 713,046 |
| 질의당 후보 수 | 46 |


## 2. ALS
ALS는 구현은 [`implicit.als.AlternatingLeastSquares`](https://benfred.github.io/implicit/api/models/cpu/als.html) 를 사용한다. preprocessing 단계에서 처리한 것대로 별점 4점 이상을 positive로 보는 implicit feedback을 사용한다.
train에 등장한 각 positive 상호작용에 값 1을 넣는다.

산출물은 다음과 같다.

- 모델: `data/processed/model_als.npz`
- 후보 점수와 순위: `data/processed/scores_als.csv`

`cand_idx`는 후보 레시피의 `recipe_idx`이고, 점수는 내적 결과를 사용하여 잠재적인 선호도를 표현한다. validation set의 각 사용자와 질의마다 점수 내림차순으로 정렬하며 동점은 `cand_idx` 오름차순으로 고정한다.

## 3. biased SVD

구현은 [surprise.SVD](https://surprise.readthedocs.io/en/stable/matrix_factorization.html) 를 사용한다. 원본 평점 4~5로 넣어 학습한다.

산출물은 다음과 같다.

- 모델: `data/processed/model_svd.pkl`
- 후보 점수와 순위: `data/processed/scores_svd.csv`

SVD의 후보 점수는 `algo.predict(uid=user_idx, iid=recipe_idx).est`를 사용한다.
ALS와 같은 방식으로 사용자별 점수 내림차순과 `cand_idx` 오름차순을 적용한다.

## 3-a. 평점 1~3을 학습에 포함한 SVD 실험

평점 1~3 상호작용을 부정적 평점으로 학습에 포함한 실험은 `--npos` 옵션으로 수행한다.
이 실험은 평점 1~3 행을 기존 train에 concat하고 원본 평점으로 학습한다. 

```bash
python3 scripts/mf_svd.py --npos
python3 scripts/mf_eval.py --score scores_svd_npos.csv
```

산출물은 다음과 같다.

- 모델: `data/processed/svd_model_svd_npos.pkl`
- 후보 점수와 순위: `data/processed/scores_svd_npos.csv`

이 실험은 보조 비교이며, 기본 후보 생성과 평가 방식은 positive 전용 SVD와 같다.

## 4. 평가 지표

matrix-factorization 평가는 사용자별로 실제 정답 하나와 해당 사용자의 negative 후보를 비교한다.
candidate ranking에서 positive 후보가 점수 상 몇 번째인지 계산해 평가한다.

- `n_score > pos`: 정답보다 높은 후보 수
- `n_score == pos`: 정답과 점수가 같은 후보 수

동점은 절반 순위를 사용하며 지표는 AUC, MRR, HR@5, NDCG@5를 계산한다.

평가 결과는 후보 종류(`lsh`, `rand`, `pop`)별로 계산하며, 같은 수의 negative를 무작위로 순위화한 chance baseline도 기록한다.
```bash
python3 scripts/mf_plot.py
```
- plot: `reports/figures/mf_metrics_comparison.png`

