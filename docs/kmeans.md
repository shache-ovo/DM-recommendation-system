# 태그 기반 K-means 실험과 LSH 연결

## 목적과 현재 범위

좋아하는 레시피와 재료가 비슷하면서 같은 요리 종류에 속하는 저칼로리 대체 레시피를 추천하는 것이 목표다.
K-means의 역할은 레시피의 태그로 군집을 만들고, LSH가 찾은 재료 유사 후보를 좁히는 것이다.
군집 번호는 요리 종류의 정답 라벨이 아니다.

이번 작업은 기존 Colab 실험을 저장소에서 실행할 수 있게 정리하고, LSH 후보와 연결하는 단계까지다.
MF를 다시 학습하거나 최종 추천 설정을 확정하지 않았다.

## 입력과 태그 구성

공유 전처리 결과 `data/processed/recipes.csv`에서 `recipe_idx >= 0`인 37,818개를 사용한다.
`recipe_idx`로 정렬한 동일한 목록에서 세 구성을 비교한다.

| 설정 | 사용 태그 | 벡터 차원 | 태그 있는 레시피 | 태그 없는 레시피 |
|---|---|---:|---:|---:|
| A_type | 음식 형태, 메뉴 종류 | 98 | 35,496 | 2,322 |
| B_type_region | A + 지역, 요리 문화 | 204 | 36,110 | 1,708 |
| C_all | 전체 태그 | 492 | 37,805 | 13 |

A에는 `pizza`, `salads`, `cakes` 같은 태그 외에도 기존 실험의 `main-dish`, `side-dishes` 같은 넓은 메뉴 분류가 들어 있다.
B는 지역 태그 106개를 단순히 추가한 설정이다. 지역에 별도 가중치를 낮춰 주지 않았다.
B에서 추가로 분류되는 614개는 음식 종류 태그 없이 지역 태그만 있는 레시피다.
C에는 건강, 영양, 재료, 시간, 계절 등의 태그도 들어 있다.

수작업 목록은 `src/dmrec/kmeans_tags.py`의 `TYPE_TAGS`, `TYPE_ADD_REGION_TAGS`에 있다.
태그 정리는 앞뒤 공백, 대소문자, 중복, 빈 문자열 제거만 한다.
`lasagne`와 `lasagna` 등은 별개 태그로 유지한다. `TAG_ALIASES`는 사용하지 않는다.
공유 파일의 13개 레시피에는 `[""]`가 들어 있어 정리 후 빈 리스트가 된다. 행 자체를 삭제하지 않는다.

## 벡터와 학습 설정

- 태그 하나를 하나의 토큰으로 사용한다. `pasta-rice-and-grains`를 여러 단어로 쪼개지 않는다.
- binary TF-IDF, smooth IDF, L2 정규화, min_df=1, max_df=1.0을 사용한다.
- IDF는 빈 태그 행을 포함한 전체 추천 대상 37,818개에서 계산한다. 학습할 때만 0 벡터 행을 제외한다.
- KMeans: init=k-means++, n_init=10, max_iter=300, random_state=42.
- k 후보: 5, 10, 15, 20, 30, 40, 50. 학습에는 각 구성의 모든 유효 레시피를 사용한다.
- silhouette는 유클리드 거리로 최대 2,000개 표본에서만 계산한다. 표본 seed도 42다.
- 상세 군집표와 연결 실험은 k=20, 50을 내보낸다. 이 둘은 비교 후보이며 최적값으로 확정한 것이 아니다.

Inertia는 군집 중심까지의 거리 제곱합이다.
각 구성에서 k와 inertia를 각각 0~1로 정규화하고, 곡선 양 끝을 잇는 직선 아래에서 그 직선까지의 최단거리가 가장 큰 지점을 knee 후보로 고른다.
계산은 `src/dmrec/kmeans.py`의 `find_knee()`에 있다. k 간격이 일정하지 않으므로 실제 k 값을 사용한다.
현재 시험한 일곱 k에서는 A, B, C 모두 k=20이 선택됐다. k=20을 기본 후보, k=50을 세분화 비교값으로 둔다.
양 끝 직선과의 거리로 knee를 찾는 간단한 방법이다. 직선이나 평평한 곡선에서는 knee를 선택하지 않는다.
실루엣, 군집 내용과 후보 확보율을 함께 보고 최종 설정을 결정한다.
A, B, C는 특성 공간과 학습 대상 수가 다르므로 점수만으로 추천 품질의 우열을 정하지 않는다.

## 실행과 산출물

Python 3.12의 별도 환경에서 `pip install -r requirements-kmeans.txt`로 설치한다.
기존 팀 MF 환경의 패키지를 이 파일로 덮어쓰지 말고 별도 가상환경을 사용한다.

```bash
python scripts/kmeans_eval.py
python scripts/kmeans_lsh.py
python -m pytest -q
```

기존 학습 점수로 knee만 다시 계산하려면 다음 명령을 사용한다. 학습과 군집표 생성을 생략한다.

```bash
python scripts/kmeans_eval.py --knee-only
```

일반 실행에서도 학습 후 같은 knee 계산과 저장을 수행한다.

| 위치 | 내용 | Git 관리 |
|---|---|---|
| notebooks/colab_kmeans_original.ipynb | 다운로드한 Colab 원본, 코드와 당시 출력 | 포함 |
| reports/tables/kmeans_colab_recipe_compare.csv | 기존 Colab 실험의 네 기준 레시피, 여섯 설정 비교표 | 포함 |
| reports/tables/kmeans_vectors.csv | 구성별 차원, 분류 가능 수 | 포함 |
| reports/tables/kmeans_scores.csv | 21개 학습의 inertia, silhouette, 군집 크기 | 포함 |
| reports/tables/kmeans_clusters.csv | 여섯 설정의 군집 크기, 중심 상위 태그 | 포함 |
| reports/tables/kmeans_recipe_compare.csv | 로컬 재실행의 네 기준 레시피 비교표 | 포함 |
| reports/figures/kmeans_k_comparison.png | 구성별 점수 변화 | 포함 |
| reports/tables/kmeans_knee_summary.csv | 구성별로 선택한 knee k와 거리 | 포함 |
| reports/tables/kmeans_knee_scores.csv | k별 정규화 값, 직선과의 거리, 선택 여부 | 포함 |
| reports/figures/kmeans_knee.png | 정규화 곡선, 양 끝 직선과 knee 위치 | 포함 |
| reports/tables/kmeans_run.json | 입력 해시, 설정, 로컬 실행 환경 | 포함 |
| data/processed/kmeans/recipe_clusters.csv | 전체 추천 대상의 ID, 설정별 군집 번호 | 제외 |
| data/processed/kmeans/lsh_설정명.csv.gz | 해당 설정에서 같은 군집 조건을 통과한 LSH 후보 | 제외 |
| reports/tables/kmeans_lsh_summary.csv | 연결 후 후보 수, 기준 레시피 확보율 | 포함 |
| reports/tables/kmeans_lsh_examples.csv | 네 기준 레시피의 LSH 후보와 통과 여부 | 포함 |

원본 Colab 결과와 점수는 소수 넷째 자리까지, 군집 예시는 모두 일치함을 확인했다(`reports/tables/kmeans_reproduction_check.json`).

## LSH 연결 결과

2026-11-23 로컬 실행. 기존 설정인 b=42, r=3, 원본 Jaccard 순위, 상위 20개 후보를 유지했다.
총 729,158쌍이며 칼로리 조건과 사용자별 이미 본 레시피 제외는 아직 적용하지 않았다.
기본 LSH에서는 37,818개 중 37,693개에 후보가 있어 확보율은 99.7%다.
같은 군집 필터를 적용하면 설정별로 75.9~90.4%가 된다. 아래 표의 평균과 확보율 분모는 37,818개 전체다.

| 설정 | 같은 군집 후보 쌍 | 남은 후보 쌍 비율 | 후보 1개 이상 확보율 | 기준 레시피당 평균 후보 |
|---|---:|---:|---:|---:|
| A_type, k=20 | 215,108 | 29.50% | 85.53% | 5.69 |
| A_type, k=50 | 160,200 | 21.97% | 79.01% | 4.24 |
| B_type_region, k=20 | 195,973 | 26.88% | 85.46% | 5.18 |
| B_type_region, k=50 | 124,398 | 17.06% | 75.86% | 3.29 |
| C_all, k=20 | 218,232 | 29.93% | 90.43% | 5.77 |
| C_all, k=50 | 126,752 | 17.38% | 77.30% | 3.35 |

k=50은 세 구성 모두 k=20보다 후보를 더 많이 줄였다.
C의 확보율이 높다는 이유만으로 C가 음식 종류를 가장 잘 유지한다고 결론 내릴 수 없다.
A는 태그가 없는 2,322개를 미분류로 처리하므로, 전체 레시피 기준 확보율의 상한이 약 93.9%다.
C는 미분류가 13개로, 이 차이도 확보율 비교에 영향을 준다. 같은 레시피 집합에서의 비교도 필요하다.
칼로리 조건과 이미 본 레시피 제외를 적용하면 후보 확보율은 더 낮아질 수 있다.

## recipe_id로 LSH와 연결하는 방법

`recipe_id`는 Food.com의 원래 번호, `recipe_idx`는 팀 전처리에서 만든 모델용 번호다.

군집표는 한 레시피에 한 행이다.

```text
recipe_id,recipe_idx,name,calories,A_type_k20,A_type_k50,B_type_region_k20,B_type_region_k50,C_all_k20,C_all_k50
```

태그가 없어 학습에서 제외된 행의 군집 번호는 -1이다.
LSH의 `recipe_id`와 `neighbor_recipe_id` 양쪽에 같은 설정 열을 연결한다.
기존 `rank`, `jaccard`, `est_jaccard`는 보존하고, 다음 조건으로 통과 여부를 정한다.

```python
same_cluster = (cluster_id >= 0) & (neighbor_cluster_id >= 0) & (cluster_id == neighbor_cluster_id)
```

자기 자신은 제외한다. 두 값이 -1인 경우는 통과하지 않는다.
원본 ID가 군집표에 없거나, 기존 `recipe_idx`와 대응이 다르거나, ID가 중복되면 실행을 중단한다.
군집 번호의 숫자는 설정, k, 학습 실행 안에서만 의미가 있다. A의 3번과 B의 3번을 서로 비교하지 않는다.

연결 요약은 기본 LSH 상위 20개 후보에서 필터를 통과한 수를 센다.
후보가 0개인 레시피도 전체 37,818개의 분모에 포함한다.
후보 확보율이 높다고 대체 추천 정확도가 높다는 뜻은 아니다. 필터로 후보가 지나치게 사라지는지도 함께 확인한다.
필요하면 LSH의 top_n을 늘린 별도 실험을 할 수 있으나, 이번에는 기존 설정을 유지했다.

칼로리 감소 비율은 아직 결정하지 않아 기본 연결에서는 적용하지 않는다.
다음은 팀에서 20% 감소 조건을 시험하기로 했을 때의 별도 실행 예다.

```bash
python scripts/kmeans_lsh.py --calorie-drop 0.2
```

별도 접미사로 저장하여 기본 결과를 덮어쓰지 않는다. 이 명령도 같은 군집 조건을 먼저 적용한다.
칼로리는 현재 데이터에 기록된 값이다. 분량을 통일한 1인분 기준이라는 보장이 없어 실제 영양 개선으로 단정할 수 없다.

MF 담당자에게는 같은 실행의 `recipe_clusters.csv`와 선택할 설정 열 이름을 전달하면 된다.
군집표는 `data/processed/` 아래에 있어 Git에 포함되지 않는다. 파일을 따로 공유하거나 `scripts/kmeans_eval.py`를 실행해 생성한다.
기존 MF 점수표의 `query_idx`, `cand_idx`는 각각 군집표의 `recipe_idx`로 연결할 수 있다.
MF 담당자의 기존 학습, 정답 후보 삽입 평가 코드는 수정하지 않았다. 최종 개인화 추천 품질은 별도 검증이 필요하다.

## 현재 확인한 한계와 다음 결정

기존 네 기준 레시피는 닭고기(3471), 샐러드(62), 라자냐(112), 케이크(142)다.
무작위로 뽑은 같은 군집 예시는 구조를 이해하기 위한 자료이며 정량적인 정답 평가가 아니다.
A는 main-dish만 가진 여러 요리를 구분하기 어렵다. k=20, 50 모두 5,064개가 같은 군집이었다.
B는 지역으로 더 나누지만, 닭고기와 파스타가 이탈리아 요리라는 이유로 함께 묶일 수 있다.
C는 닭고기 등 재료를 구분하기도 하지만 건강, 계절 등의 기준으로 서로 다른 음식 형태가 함께 묶일 수 있다.
C의 k=20에서 가장 큰 군집 3,878개의 상위 태그에는 `low-cholesterol`, `healthy-2`, `low-saturated-fat`, `low-calorie`가 있다.
원본과 저칼로리 대체 후보가 건강 태그 때문에 서로 다른 군집에 들어가면, 같은 군집 조건이 적절한 후보를 제외할 수 있다.
이는 현재 확인한 위험 가능성이다. 실제로 제외되는 후보를 확인하고, 필요하면 건강, 영양, 메타 태그를 뺀 구성을 추가로 비교한다.

다음에는 같은 기준 레시피, 같은 LSH 후보에서 여섯 설정의 통과 결과를 함께 평가한다.
서로 다른 음식 종류를 일정한 규칙으로 표본 추출하고, 대체로 적절한지 평가할 기준을 정한다.
후보 확보율과 음식 종류 유지 여부, 칼로리 조건을 함께 본 뒤 최종 설정과 k를 선택한다.
이때도 LSH + 칼로리 조건만 적용한 결과를 기준선으로 두면 군집 필터의 추가 효과를 확인할 수 있다.

## 구현과 검증

학습 알고리즘은 scikit-learn의 KMeans, TfidfVectorizer, silhouette_score를 적용했다.
검증: 전체 데이터로 21개 학습과 여섯 LSH 필터를 실행했고, 100개 레시피로 스크립트 전체 흐름을 확인했다. pytest는 63개 통과했고, 선택 라이브러리 datasketch 미설치로 1개는 건너뛰었다.
