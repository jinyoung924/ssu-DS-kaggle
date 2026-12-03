# 제출 파일 기록

파일 이름은 `MMDD_NN_전략.csv`이다. 만든 날짜, 전체 제출 순서(01부터 이어지는 번호, 날짜가 바뀌어도 이어짐), 사용한 전략(영어)을 뜻한다. 이름순으로 정렬하면 만든 순서가 된다.

- csv 파일은 용량 때문에 git에 올리지 않는다(`.gitignore`). 이 표만 공유한다. 파일이 필요하면 만든 사람에게 받거나 아래 run id로 다시 만든다.
- 로컬 점수와 LB의 원본 기록은 루트의 `experiments.csv`에 있다. run id로 찾는다.

| # | 파일 | 전략 | 로컬 Recall@20 (seed 42) | LB | run id |
|---|---|---|---|---|---|
| 01 | `1127_01_ease_baseline.csv` | EASE (reg 500, 인기 상위 1만 아이템만 후보) | 0.04829 | 0.04943 | `1127-160145_ease` |
| 02 | `1127_02_blend_ordering_artifact.csv` | 시간 감쇠 EASE, ItemKNN, 텍스트 유사도, 브랜드·카테고리 선호를 섞은 blend + Ordering Artifact(리뷰 파일에서 가까이 등장한 유저들의 구매) | 0.07052 | – | `1127-174918_blend_best` |
| 03 | `1127_03_blend_no_artifact.csv` | 02에서 Artifact를 뺀 blend (보고서 비교용) | 0.06287 | – | `1127-175452_blend_noartifact` |
| 04 | `1127_04_blend_artifact_lightgcn.csv` | 02 + LightGCN (Kaggle GPU에서 학습) | 0.07148 | – | `1127-230139_blend_blend_lightgcn` |
| 05 | `1128_05_rerank_v2_binary_neg30pct.csv` | 재정렬 v2: CEASE blend 후보 top-100을 LightGBM으로 재정렬. binary, 오답 행 30%만 샘플링, 학습 split 8개, 유저 4묶음 | 0.07727 | – | `1128-023920_rerank2_N100` |
| 06 | `1128_06_rerank_v2_binary_allneg.csv` | 05와 같고 오답 행을 모두 사용 | 0.07722 | – | `1128-031829_rerank2_N100` |
| 07 | `1128_07_rerank_v2_lambdarank.csv` | 06의 학습 목표를 lambdarank로 | 0.07757 | – | `1128-034138_rerank2_N100` |
| 08 | `1128_08_rerank_v2_ensemble_binary_lambdarank.csv` | 06과 07의 점수 평균 | 0.07799 | – | `1128-034448_rerank_ens_2runs` |
| 09 | `1128_09_blend_cease_artifact.csv` | CEASE-A blend: Artifact를 CEASE의 Gram에 결합. 재정렬 없음 | 0.07273 | – | `1128-045008_blend_blend_cease_artifact` |
| 10 | `1128_10_rerank_v3_binary.csv` | 재정렬 v3: 09의 후보 top-100을 LightGBM으로 재정렬. binary, 오답 행 모두 | 0.07804 | – | `1128-050944_rerank2_N100` |
| 11 | `1128_11_rerank_v3_lambdarank.csv` | 10의 학습 목표를 lambdarank로 | 0.07829 (3개 평균 0.07757) | 0.07946 | `1128-053233_rerank2_N100` |
| 12 | `1128_12_rerank_v3_ensemble_binary_lambdarank.csv` | 10과 11의 점수 평균 | 0.07812 | – | `1128-053445_rerank_ens_2runs` |
| 13 | `1128_13_rerank_v3_lambdarank_16splits_3bags.csv` | 11 + 학습 split 16개 + 유저 묶음 나누기 3번 평균 | 0.07872 (3개 평균 0.07822) | 예상 약 0.080 | `1128-120025_rerank2_N100` |
| 14 | `1129_14_rerank_v3_lambdarank_9splits_3bags.csv` | 11 + 유저 묶음 나누기 3번 평균 (학습 split은 11과 같은 9개). 16GB RAM PC에서 재현 (`docs/개선안_03.md` 3장) | 0.07896 | 예상 약 0.080 | `1129-025006_rerank2_N100` |
| 15 | `1129_15_rerank_v3_lambdarank_9splits_3bags_review.csv` | 14 + 리뷰 본문 feature 4개 (`--extra rv`: 리뷰 TF-IDF 아이템 유사도 합·최대·개수, 유저가 쓴 리뷰와 아이템 리뷰의 코사인). 14와 짝지은 비교: seed 42 +0.00114 (z 2.26), 평가 split 3개 평균 +0.00139 (z 4.47) (`docs/개선안_03.md` 2-4) | 0.08009 | 예상 약 0.081 | `1129-035320_rerank2_N100` |
| 16 | `1129_16_rerank_v3_lambdarank_9splits_5bags_review.csv` | 15를 유저 묶음 나누기 5번 평균으로 (bag 0~2는 15와 같음). 15와 짝지은 비교: seed 42 +0.00024 (z 0.87, 잡음 범위지만 같은 모델의 평균만 늘린 것) (`docs/개선안_03.md` 6장) | 0.08033 | 0.08056 | `1129-061243_rerank2_N100` |
| 17 | `1129_17_rerank_v4_lambdarank_9splits_5bags_review_minleaf3000.csv` | 재정렬 v4: 16의 후보 생성기(CEASE-A)에 리뷰 본문 유사도를 더하고, LightGBM leaf당 최소 행 수를 1000 → 3000으로. 나머지는 16과 같음. 16의 설정 대비 평가 split 3개 평균 +0.00094 (z 2.96, 세 split 모두 상승, 1 bag). 16과 짝지은 비교: seed 42 +0.00069 (z 1.47). 16과 유저당 추천 20개 중 평균 17.6개가 같다 (`docs/개선안_03.md` 8·10장) | **0.08101** | **0.08144** | `1129-130221_rerank2_N100` |
| 18 | `1129_18_rerank_v4_lambdarank_9splits_10bags_review_minleaf3000.csv` | 17을 유저 묶음 나누기 10번 평균으로. 17(bag 0~4)과 같은 설정을 `--seed 5`로 돌린 run(bag 5~9, `1129-165816_rerank2_N100`, 단독 0.08101)과 점수 평균 (`rerank_ens --avg score`). 17과 짝지은 비교: seed 42 −0.00004 (z −0.17). 17과 유저당 추천 20개 중 평균 19.3개가 같다 → 17과 사실상 같은 파일 (`docs/개선안_03.md` 11장) | 0.08097 | – | `1129-182004_rerank_ens_2runs` |
| 19 | `1129_19_rerank_v4_lambdarank_9splits_5bags_review_minleaf3000_newsig.csv` | 17 + 새 신호 4묶음 (`--extra tk,pl,mf,nbs`: 시간대 인기도, 파일 위치 넓은 범위 인기도, PureSVD 잠재요인, 파일 이웃 좌우 구분). 17의 설정 대비 평가 split 3개 평균 +0.00083 (z 2.43, 세 split 모두 상승, 1 bag). 17과 짝지은 비교: seed 42 +0.00141 (z 2.74). 17과 유저당 추천 20개 중 평균 16.7개가 같다. LB는 17보다 +0.00187 (`docs/개선안_03.md` 12장) | **0.08243** | **0.08331** | `1129-200427_rerank2_N100` |
| 20 | `1203_20_rerank_v5_cand200_5bags.csv` | **현재 최고.** 재정렬 v5: 후보를 100개에서 200개로 늘리고, 1차 LightGBM으로 80개를 고른 뒤 2차 LightGBM(lambdarank, 5번 평균)으로 재정렬. 새 feature: iALS, 연결된 구매 시점의 판매 밀도(`tl`), 후보 목록 안의 경쟁(`ctx`, `c2`), 구매자 성향(`prof`). 학습 split 8개. 같은 시험(유저 4묶음, split 8개, 1번 학습)에서 #19 방식 대비 +0.0013 (8개 모두 상승). 로컬 값은 #01~19와 재는 법이 조금 달라 나란히 비교하면 안 된다 (평가 split도 다른 유저로 학습에 쓴다). 코드: `scripts/v5/` | 0.08442 (split 8개 평균 0.08256) | **0.08507** | `1203-054337_rerank_v5_fin` |

- LB가 "–"인 파일은 `experiments.csv`에 LB 기록이 없다 (제출하지 않았거나, 제출했지만 기록하지 않음).
- 로컬 점수는 대부분 seed 42 split 하나에서 잰 값이다. 이 경우 0.001 안팎의 차이는 잡음이라 단순 비교하면 안 된다 (`docs/개선 계획_02.md` 1-2). 11과 13은 평가 split 3개의 평균도 함께 적었다.
- 08과 12의 앙상블은 서로 다른 모델을 섞는 방식이라 더 이상 쓰지 않는다 (`docs/개선 계획_02.md` 2-1).
- 재정렬 v2·v3의 설정은 `configs/rerank_v2.yaml`, `configs/rerank_v3.yaml`, 13의 재현 명령은 `docs/개선 계획_02.md` 4-2에 있다.

## 새 제출을 추가할 때

스크립트는 제출 파일을 `outputs/submissions/<run_id>.csv`로 만든다. 제출하기 전에 다음 번호로 이름을 바꾸고 이 표에 한 줄 추가한다.

```bash
mv outputs/submissions/<run_id>.csv outputs/submissions/MMDD_14_<strategy>.csv
# LB가 나오면 experiments.csv에도 기록 (run id 기준)
uv run python -m src.experiments lb <run_id> <public score>
```
