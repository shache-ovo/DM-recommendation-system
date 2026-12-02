# DM-recommendation-system

취향을 맞춘 건강한 레시피 추천 시스템 (아주대학교 SCE331 데이터마이닝 팀 프로젝트)

> 초안이다. "작성 예정"으로 표시한 절은 해당 단계가 끝나면 채운다.

## Overview

Food.com 레시피와 사용자 상호작용 데이터로, 사용자의 취향에 맞으면서 영양 면에서 더 나은 레시피를 추천한다.
상호작용은 implicit feedback으로 다룬다.

파이프라인은 다음과 같다.

1. 전처리: 레시피의 영양·재료·태그를 파싱하고, 상호작용을 정제·필터링·분할한다.
2. MinHash + LSH: 사용자가 좋아한 레시피와 재료 집합이 비슷한 레시피를 후보로 검색한다.
3. k-means: 태그를 TF-IDF로 바꿔 레시피를 군집화하고, 같은 요리 종류의 대체 후보를 좁힌다.
4. Matrix factorization: 사용자별 후보 레시피의 취향 점수를 계산한다.
5. 최종 선택 계획: 같은 군집이고 칼로리 감소 조건을 만족하는 후보에서 사용자 취향 점수가 높은 레시피를 고른다. 감소 비율과 최종 군집 설정은 아직 실험 중이다.

## Team

팀 번호: 15

| 이름 | 학번 | 담당 |
|---|---|---|
| 오현성 | 202220719 | 전처리, MinHash + LSH |
| 장민우 | 작성 예정 | k-means, 발표 |
| 김수빈 | 202220716 | Matrix factorization, 평가 |

## Repository layout

```
configs/default.yaml     실험 설정 (seed, 경로, 전처리·분할·MinHash·LSH 값)
src/dmrec/               팀이 작성한 코드 (전처리, MinHash, LSH)
scripts/                 실행 스크립트 (데이터 다운로드·검증 등)
tests/                   단위 테스트
data/foodcom/            원본 데이터 (커밋하지 않음, 체크섬만 커밋)
data/processed/          가공 산출물 (커밋하지 않음)
reports/tables/          집계 표 (CSV, JSON)
reports/figures/         보고서용 그림
docs/                    데이터 출처, 산출물 스키마, 전처리 결정 문서
requirements.txt         실행 환경
requirements-dev.txt     검증용 비교 라이브러리
```

k-means 실행 코드는 `scripts/kmeans_eval.py`, LSH 연결은 `scripts/kmeans_lsh.py`에 있다.
함수는 `src/dmrec/kmeans.py`, `src/dmrec/kmeans_lsh.py`, 수작업 태그 목록은 `src/dmrec/kmeans_tags.py`에 있다.
Colab 원본은 `notebooks/colab_kmeans_original.ipynb`에 보관했다.

## Environment/setup

Python 3.13에서 확인했다.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MinHash/LSH 구현을 라이브러리와 비교 검증할 때만 `pip install -r requirements-dev.txt`를 쓴다.

K-means는 Python 3.12에서 확인했다. 필요한 패키지 버전은 `requirements-kmeans.txt`에 있다.
Windows PowerShell에서는 별도 가상환경을 만들어 실행한다.

```powershell
py -3.12 -m venv .venv-kmeans
.venv-kmeans/Scripts/python.exe -m pip install -r requirements-kmeans.txt
.venv-kmeans/Scripts/python.exe scripts/kmeans_eval.py
.venv-kmeans/Scripts/python.exe scripts/kmeans_lsh.py
```

아래 명령의 `python3` 대신 해당 가상환경의 Python 경로를 사용할 수 있다.

## Data sources and acquisition

- 데이터: Food.com Recipes and Interactions [1]
- 제공 페이지: https://cseweb.ucsd.edu/~jmcauley/datasets.html#foodcom
- 다운로드 페이지: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
- 접근일: 2026-11-09
- 규모: 레시피 231,637개, 사용자 226,570명, 상호작용 1,132,367건
- 사용 파일: `RAW_recipes.csv`, `RAW_interactions.csv`

원본 파일은 저장소에 포함하지 않는다. 아래 명령으로 내려받고 체크섬을 확인한다.

```bash
bash scripts/download_data.sh             # data/foodcom/ 에 내려받고 검증
python3 scripts/verify_data.py --counts   # 이미 받은 파일을 다시 검증
```

다운로드가 실패하면 Kaggle 페이지에서 직접 내려받아 두 CSV를 `data/foodcom/`에 둔다.
출처, license, 컬럼, 체크섬은 [docs/data_source.md](docs/data_source.md)에 정리했다.

## Preprocessing

```bash
python3 scripts/preprocess.py   # 약 30초. data/processed/ 에 산출물, reports/tables/ 에 단계별 행 수
```

적용 순서와 결과(기본 설정)는 다음과 같다.

| 단계 | 상호작용 | 사용자 | 레시피 |
|---|---|---|---|
| 원본 | 1,132,367 | 226,570 | 231,637 |
| 칼로리 0 또는 상위 0.1% 레시피 제거 | 1,131,241 | 226,330 | 231,352 |
| 평점 4 이상만 양성으로 | 1,002,781 | 180,144 | 217,299 |
| 5-core (사용자·레시피 모두 양성 5건 이상) | 498,200 | 16,032 | 37,819 |

사용자별로 시간순 정렬해 마지막 양성 1건을 test, 그 앞 1건을 validation, 나머지를 train으로 나눈다.
결과는 train 466,136건, validation 16,029건, test 16,028건이다.
평가 집합에는 train에 등장한 레시피만 남긴다.

설정값은 `configs/default.yaml`의 `preprocess`, `split`에 있다.

- 산출물의 컬럼과 사용 예: [docs/data_schema.md](docs/data_schema.md)
- 각 규칙을 정한 근거와 한계: [docs/preprocessing.md](docs/preprocessing.md)

## Algorithms

수업에서 다룬 알고리즘 세 가지를 쓴다.

| 알고리즘 | 역할 | 입력 |
|---|---|---|
| MinHash + LSH | 재료가 비슷한 레시피를 후보로 검색 | 레시피의 재료 집합 (Jaccard 유사도) |
| k-means | 같은 요리 종류의 대체 후보를 좁히기 위한 레시피 군집화 | 태그 TF-IDF, A: 음식 종류, B: 음식 종류 + 지역, C: 전체 태그 |
| Regularized latent-factor matrix factorization (user/item bias 포함) | 사용자별 취향 점수 | 사용자-레시피 상호작용 |

MinHash와 LSH는 직접 구현한다.

- MinHash: 재료 이름을 정규화해 집합을 만들고 길이 128의 시그니처로 Jaccard를 추정한다. 구현, 정규화 규칙, 추정 오차는 [docs/minhash.md](docs/minhash.md)에 있다.
- LSH: 시그니처를 band로 나눠 버킷에 넣고, 같은 버킷에 든 레시피만 후보로 삼아 정확한 Jaccard로 순위를 매긴다(b = 42, r = 3). 구현과 조회 방법은 [docs/lsh.md](docs/lsh.md), 정확한 Jaccard와 비교한 평가는 [docs/lsh_eval.md](docs/lsh_eval.md)에 있다.
- k-means: scikit-learn의 KMeans를 적용했다. A, B, C와 k 후보를 비교하고 `recipe_id`, `recipe_idx`, 설정별 군집 번호를 내보낸다. 목적, 결과 해석과 LSH 연결 규칙은 [docs/kmeans.md](docs/kmeans.md)에 있다.
- matrix factorization: implicit, surprise library를 사용했다. 자세한 방식은 [docs/matrix_factorization.md](docs/matrix_factorization.md)에 있다.
- health score: 칼로리 순위, 단백질 밀도, 제한 영양소 밀도를 계산한다. 자세한 방식은 [docs/health_score.md](docs/health_score.md)에 있다.
- final evaluation: MF 점수와 health score를 합산해 후보를 재정렬하고, cluster 필터를 적용한 뒤, 최종 추천을 고른다. 자세한 방식은 [docs/final_evaluation.md](docs/final_evaluation.md)에 있다.

## Experiment commands/configurations

공통 설정은 `configs/default.yaml`, K-means 설정은 `configs/kmeans.yaml`에 있다. random seed는 42다.

```bash
python3 -m pytest                  # 단위 테스트
bash scripts/download_data.sh      # 1. 원본 데이터 받기
python3 scripts/preprocess.py      # 2. 전처리: data/processed/
python3 scripts/build_minhash.py   # 3. 재료 집합과 MinHash 시그니처: data/processed/
python3 scripts/build_lsh.py       # 4. LSH 인덱스와 유사 레시피 표: data/processed/lsh_neighbors.csv
```

공유 전처리 결과의 `recipes.csv`가 있으면 전처리를 다시 실행하지 않고 K-means부터 실행할 수 있다.

```bash
python3 scripts/kmeans_eval.py     # A/B/C, k=5,10,15,20,30,40,50 비교, k=20/50 군집표 저장
python3 scripts/kmeans_eval.py --knee-only  # 저장된 점수표에서 knee만 계산
python3 scripts/kmeans_lsh.py      # 기존 lsh_neighbors.csv에 군집표 연결, 여섯 설정의 후보 확보율 비교
```

두 번째 명령은 `data/processed/lsh_neighbors.csv`가 필요하다. 기존 파일이 없으면 위의 MinHash, LSH 생성 단계를 먼저 실행한다.

Matrix factorization 학습과 후보 점수는 다음 스크립트로 만든다.

```bash
python3 scripts/mf_als.py --split test       # ALS 후보 점수
python3 scripts/mf_svd.py --split test       # biased SVD 후보 점수
```

## Evaluation

```bash
python3 scripts/health_score.py     # 후보 레시피별 health score 계산
python3 scripts/evaluation.py       # MF + health score + clustering
python3 scripts/test_example.py     # evaluation 설정으로 추천 결과 확인
```

health score는 총 3가지를 사용한다. (1) 칼로리 순위, (2) 단백질 밀도, (3) 제한 영양소 밀도. 

전체 evaluation은 `scripts/evaluation.py`에서 수행한다. 후보 레시피를 MF 점수와 health score로 재정렬하고, 같은 군집 필터를 적용한 뒤, 추천 리스트의 취향 유지율, 채움률 등을 계산한다. 설정별 결과는 `reports/tables/reranking_sweep.csv`에 저장된다.



## Reproducing tables/figures

```bash
python3 scripts/eda.py     # 원본 데이터 EDA: reports/tables/, reports/figures/ (약 1분)
python3 scripts/preprocess_alternatives.py   # k 와 분할 방식 비교 표: reports/tables/preprocess_alternatives.csv (약 30초)
python3 scripts/minhash_eval.py              # MinHash 추정 오차 표와 그림 (약 30초)
python3 scripts/ingredient_variants.py       # 재료 집합 만드는 방법 비교 표 (약 4분)
python3 scripts/lsh_eval.py                  # LSH 설정별 재현율·속도 표, S-curve 그림 (약 1분 30초)
python3 scripts/lsh_user_hit.py              # 유사 레시피를 추천 후보로 썼을 때의 정답 포함률 (약 1분 30초)
python3 scripts/kmeans_eval.py               # K-means 점수, 군집 요약, 예시, 그래프, 군집표
python3 scripts/kmeans_lsh.py                # 같은 군집 필터 적용 후 남는 LSH 후보 수, 기준 레시피 확보율
python3 scripts/mf_eval.py                   # MF 평가
python3 scripts/mf_plot.py                   # 그래프
python3 scripts/evaluation_plot.py           # clustering, λ 변화에 따른 취향-건강 trade-off
```

EDA 결과 해설은 [docs/eda.md](docs/eda.md)에 있다. 나머지 표와 그림: 작성 예정

## References and external code

[1] B. P. Majumder, S. Li, J. Ni, and J. McAuley, "Generating personalized recipes from historical user preferences," in *Proc. EMNLP*, 2019.

K-means는 [scikit-learn KMeans](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.KMeans.html), 태그 벡터는 TfidfVectorizer, 보조 평가는 silhouette_score를 사용했다. scikit-learn은 BSD-3-Clause 라이선스다.

[2] A. Drewnowski, “The Nutrient Rich Foods Index helps to identify healthy, affordable foods,” The American Journal of Clinical Nutrition, vol. 91, no. 4, pp. 1095S–1101S, Apr. 2010, doi: 10.3945/ajcn.2010.28450D. 

## AI-use statement

작성 예정
