# [SSU-DataScience] Amazon top-k recommendation

Kaggle: https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation
Task: test user마다 top-20 item 추천 / Metric: Recall@20 / 하루 제출 5회

## 이어서 하기 (12-03 기준)

- **보고서용 정리**: [docs/보고서용_정리.md](docs/보고서용_정리.md). 무엇을 했고 무엇이 효과가 있었는지, 점수 변화, 효과가 없었던 시도, 재현 방법을 한 문서에 모았다.
- **최종 제출 (현재 최고, #20)**: `outputs/submissions/1203_20_rerank_v5_cand200_5bags.csv` (`scripts/v5/`), **LB 0.08507**
  - 방법: 후보를 100개에서 200개로 늘리고, 1차 LightGBM으로 80개를 고른 뒤 2차 LightGBM으로 20개를 고른다. 새 feature는 iALS, 연결된 구매 시점의 판매 밀도, 후보끼리의 경쟁, 구매자 성향이다.
  - 점수: 같은 시험(split 8개, 유저 4묶음, 1번 학습)에서 #19 방식 0.08075 → 0.08209 (8개 모두 상승), 5번 평균 0.08256. LB는 #19보다 +0.00176.
  - 재현: `bash scripts/v5/run.sh`. 근거: [docs/개선안_03.md](docs/개선안_03.md) 14장.
- **이전 최고 (#19)**: `outputs/submissions/1129_19_rerank_v4_lambdarank_9splits_5bags_review_minleaf3000_newsig.csv` (`configs/rerank_v4.yaml` + `--extra rv,tk,pl,mf,nbs`), **LB 0.08331**
  - 방법: #17에 새 신호 4묶음을 더했다. 시간대 인기도(`tk`), 파일 위치 넓은 범위 인기도(`pl`), PureSVD 잠재요인(`mf`), 파일 이웃 좌우 구분(`nbs`).
  - 점수: 로컬 seed 42 0.08243 (#17 대비 +0.00141, z 2.74), LB 0.08331 (#17 대비 +0.00187). 평가 split 3개 평균으로는 #17의 설정 대비 +0.00083 (z 2.43, 세 split 모두 상승).
  - 재현 명령과 근거: [docs/개선안_03.md](docs/개선안_03.md) 12장.
- **그 전 최고 (#17)**: `outputs/submissions/1129_17_rerank_v4_lambdarank_9splits_5bags_review_minleaf3000.csv` (`configs/rerank_v4.yaml`), LB 0.08144
  - 방법: #16에서 두 가지를 바꿨다. 후보 생성기(CEASE-A)에 리뷰 본문 유사도를 더했고(v4), LightGBM leaf당 최소 행 수를 1000 → 3000으로 올렸다.
  - 점수: 로컬 seed 42 0.08101 (#16 대비 +0.00069), LB 0.08144 (#16 대비 +0.00088). 평가 split 3개 평균으로는 #16의 설정 대비 +0.00094 (z 2.96, 세 split 모두 상승).
  - 재현 명령과 근거: [docs/개선안_03.md](docs/개선안_03.md) 8·10장.
- **더 이전 (#16)**: `outputs/submissions/1129_16_rerank_v3_lambdarank_9splits_5bags_review.csv`, LB 0.08056 (그 전 최고인 11번 파일 0.07946보다 +0.0011)
  - 방법: CEASE-A blend 후보 top-100 → LightGBM lambdarank 재정렬 + **리뷰 본문 feature 4개** (`--extra rv`), 학습 split 9개, 유저 묶음 나누기 5번 평균. 리뷰 feature는 평가 split 3개 평균 +0.00139 (z 4.47)로 채택 기준을 넘었다.
  - 재현 명령과 근거: [docs/개선안_03.md](docs/개선안_03.md) 2·3·6장. 전체 제출 기록: [outputs/submissions/README.md](outputs/submissions/README.md)
- **읽는 순서**: [11-27_exp.md](11-27_exp.md)(blend, Ordering Artifact) → [docs/개선안_01.md](docs/개선안_01.md)(재정렬 도입, 유저 누출 문제) → [docs/개선 계획_02.md](docs/개선%20계획_02.md)(평가 강화, 재현 명령) → [docs/개선안_03.md](docs/개선안_03.md)(데이터 생성 규칙, 리뷰 본문, 현재 최고)
- **재현에 필요한 것**:
  - `data/raw/`에 대회 데이터 (아래 Setup).
  - 재정렬 feature 캐시(`data/processed/rerank/`, split당 약 1.1GB)는 git에 없다. 학습 명령을 실행하면 없는 캐시를 자동으로 만든다. split 하나에 약 15분이고, 현재 최고 설정은 split 9개와 제출용 1개가 필요해 처음에는 2~3시간 걸린다. 16GB RAM(`docs/개선안_03.md` 3-1)과 32GB RAM에서 확인했다.
  - 그다음 `docs/개선안_03.md` 12-5의 명령으로 평가와 제출 파일을 만든다 (약 125분, #17은 10장의 명령으로 약 95분). v4는 후보가 달라 split 캐시를 따로 만든다 (`rerank_v4_*`).
  - 현재 최고 설정은 Kaggle GPU 결과(`data/external/`)를 쓰지 않는다.
- **실험 규칙** (지금까지 지켜 온 것):
  - 새 변경은 `--eval-seeds 42 1 2 --compare <기준 run id>`로 평가한다. z ≥ 2이면서 세 split 모두 같은 방향일 때만 채택한다. seed 42 하나만 보면 0.001 안팎의 차이는 잡음이다.
  - 서로 다른 모델을 가중치로 섞는 앙상블은 하지 않는다. 가중치를 로컬 정답에 맞추는 것 자체가 과적합이다.
  - 재정렬은 유저 단위로 학습과 평가를 나눈다(`--folds`). 같은 유저로 학습하면 정답 쌍을 외워 점수가 0.084까지 부풀려진다 (`docs/개선안_01.md` 4-1).
- **다음 후보**: 상품 이미지 임베딩 (`kaggle/image_embed_gpu.py`, `docs/개선안_03.md` 12-6). 목표 LB 0.085는 #20(0.08507)으로 넘었다. 지금 재정렬이 놓치는 신호를 분석으로 먼저 확인하고, 그 뒤에 feature를 만드는 순서를 권한다.
- **대회 규칙**: 원본 Amazon Reviews 데이터를 내려받아 test 정답을 찾는 것은 금지다. 대회 데이터는 재배포할 수 없어 `data/`는 git에 올리지 않는다.

## Setup

```bash
uv sync                    # 기본 (numpy, pandas, scipy, pyyaml)
uv sync --extra torch      # LightGCN
uv sync --extra notebook   # EDA notebook
```

데이터: 대회 Data 탭의 파일 5개를 `data/raw/`에 넣는다.

```
data/raw/train.csv  test.csv  sample_submission.csv  item_meta.jsonl  train_reviews.jsonl
```

Kaggle CLI를 쓰는 경우 (`~/.kaggle/kaggle.json` 설정 후):

```bash
uv run kaggle competitions download -c ssu-data-science-amazon-top-k-recommendation -p data/raw
```

## Workflow

```bash
# 1. 로컬 validation 실험 -> experiments.csv에 valid Recall@20 기록
uv run python -m src.train --config configs/ease.yaml --name reg500

# 1-1. blend 가중치 탐색 (component는 한 번만 학습) -> configs/blend_*.yaml
uv run python -m scripts.tune_blend configs/tune/final_artifact.yaml

# 2. 괜찮은 run을 train 전체로 재학습 -> outputs/submissions/<run_id>.csv
uv run python -m src.predict --from-run <run_id>
#    제출 전에 MMDD_NN_<strategy>.csv로 이름을 바꾸고 outputs/submissions/README.md 표에 한 줄 추가

# 3. 제출 (웹 업로드 또는 CLI)
uv run kaggle competitions submit -c ssu-data-science-amazon-top-k-recommendation \
    -f outputs/submissions/MMDD_NN_<strategy>.csv -m "<run_id>"

# 4. public LB 점수 기록 -> local score와 LB가 같은 방향으로 움직이는지 확인
uv run python -m src.experiments lb <submit_run_id> 0.0812
uv run python -m src.experiments show
```

## Local validation

`src/split.py`: user별로 interaction 일부(`ratio`, 기본 10%)를 valid로 뗀다.
test 정답이 그 user의 train에 없다는 조건을 그대로 따른다.

- 기본은 랜덤 분리 (`mode: random`, 대회 가이드 권장). `mode: time`이면 user별 마지막 interaction, `auto`면 time column이 있을 때 time
- interaction이 `min_items` 미만인 user는 전부 train에 남김
- 기본적으로 test.csv에 있는 user만 평가 (`eval.test_users_only`)

split 설정은 config의 `split:` 섹션으로 바꿀 수 있다 (기본값은 `src/common.py`의 `DEFAULTS`).
split을 바꾸면 이전 run과 점수를 직접 비교할 수 없으니 note에 남길 것.

## Models

| config | 설명 |
|---|---|
| `popular.yaml` | 인기순 (하한선) |
| `itemknn.yaml` | item-item cosine CF |
| `ease.yaml` | EASE, item 수가 많으면 `max_items`로 후보 제한 |
| `lightgcn.yaml` | LightGCN + BPR, `eval_every`마다 valid 측정 후 early stopping |
| `blend_best.yaml` | 11-27 blend (Ordering Artifact 사용). `scripts/tune_blend.py`가 생성 |
| `blend_noartifact.yaml` | Artifact 없는 최고 blend (보고서 비교용) |
| `blend_cease_artifact.yaml` | CEASE-A 중심 blend (valid 0.0727) |
| `rerank_v3.yaml` | CEASE-A blend 후보 top-100 → LightGBM 재정렬. `--extra rv`(리뷰 본문 feature)와 함께 쓴다. seed 42 0.08033 (5번 평균), LB 0.08056. `scripts/rerank2.py`로 실행 |
| `rerank_v4.yaml` | #17~#19의 설정이고, #20(`scripts/v5/`)도 이 후보 모델을 쓴다. v3의 CEASE-A Gram에 리뷰 본문 유사도를 더한 후보 (`rev_alpha` 10). `--extra rv,tk,pl,mf,nbs --min-leaf 3000`과 함께 쓴다. seed 42 0.08243, LB 0.08331 (#19, 5번 평균). `--extra rv`만 쓰면 #17 (0.08101, LB 0.08144) |

재정렬은 split 여러 개로 학습하고, 유저를 묶음으로 나눠 평가·제출 유저를 학습에서 빼야 한다 (같은 유저로 학습하면 정답 쌍을 외워 점수가 부풀려짐). 실행 순서와 근거는 `docs/개선안_01.md` 5-2장, 현재 최고 설정과 재현 명령은 `docs/개선안_03.md` 6장.

`scripts/rerank2.py`의 주요 옵션:

| 옵션 | 설명 |
|---|---|
| `--train-seeds`, `--eval-seeds` | 학습·평가 split. 평가 split이 여러 개면 하나씩 평가로 두고 나머지 split으로 학습해 평균을 낸다 (학습 split 수는 같게 유지) |
| `--compare <run_id>` | 같은 평가 split에서 유저별 적중 차이로 짝지은 표준오차와 split 평균 z를 출력. split 하나의 단순 비교는 0.001 안팎의 차이를 구분하지 못한다 |
| `--bags N` | 유저 묶음 나누기와 LightGBM seed를 바꿔 N번 학습하고 점수를 평균 (분산 줄이기) |
| `--extra rv` | 추가 feature 묶음: 리뷰 본문 (리뷰 TF-IDF 아이템 유사도, 유저가 쓴 리뷰 ↔ 아이템 리뷰). **현재 최고 설정에 쓴다** (`docs/개선안_03.md` 2장) |
| `--extra tk,pl,mf,nbs` | 새 신호 4묶음: 시간대 인기도, 파일 위치 넓은 범위 인기도, PureSVD 잠재요인, 파일 이웃 좌우 구분. 평가 split 3개 평균 +0.00083 (z 2.43, 세 split 모두 상승)으로 채택. **현재 최고(#19)에 쓴다.** `--drop`에 `pl1_max,pl5_max`를 더한다 (`docs/개선안_03.md` 12장) |
| `--extra sd`, `rv2`, `uk` | 같은 날 동시구매 / 리뷰 feature 2차 / 유저–유저 이웃. 효과가 없어 쓰지 않는다 |
| `--extra vp`, `dfa`, `nbm`, `mfx`, `cq` | 리뷰 구매 인증·도움 투표 / 상품 등록일 / 파일 이웃 잠재요인 / PureSVD 차수 256·512 / 후보 목록 빈도. 현재 최고 위에 남는 몫이 없어 쓰지 않는다 (`docs/개선안_03.md` 13장) |
| `--extra im`, `te` | 상품 대표 이미지 / 상품 텍스트 문장 임베딩 유사도. `kaggle/image_embed_gpu.py`, `kaggle/text_embed_gpu.py`의 결과가 `data/external/`에 있어야 한다. 아직 시험하지 않았다 |
| `--objective`, `--min-leaf`, `--leaves` | LightGBM 학습 목표와 정규화. 현재 최고는 `lambdarank`, `--min-leaf 3000 --leaves 31`. `rank_xendcg`는 lambdarank보다 나빠 쓰지 않는다 (`docs/개선안_03.md` 9·10장) |
| `--build-only <seeds>` | split별 feature 캐시만 만든다 (`--extra`도 함께) |
| `--submit` | 모든 split으로 최종 모델을 학습해 `outputs/submissions/<run_id>.csv` 생성 |

- 새 feature 묶음은 본 시험(약 50분) 전에 `scripts/rerank_probe.py`로 빠르게 거를 수 있다. 기준 run 점수 위에 보정만 배우는 방식이라 본 시험보다 약 1/3로 작게 잰다 (`docs/개선안_03.md` 12-2).
- 같은 설정을 `--seed`만 바꿔 돌린 run끼리는 `scripts/rerank_ens.py --avg score`로 점수를 평균하면 bag 수를 늘린 것과 같다. 5 → 10 bags는 효과가 없었다 (11장).

blend에 쓰는 component (`src/models/`, 실험 근거는 `11-27_exp.md`):

| model | 설명 |
|---|---|
| `easetime` | EASE의 Gram을 시간 감쇠로 가중 (`tau_days`). `reg_pop`(EDLAE 정규화), `user_pow` 옵션 |
| `cease` | 시간 감쇠 EASE의 Gram에 텍스트 유사도(`alpha`), 같은 브랜드(`beta`), 파일 위치 구간 동시등장(`pos_gamma`, `pos_bin`)을 더함. CEASE-A = `pos_gamma` 0.05, `pos_bin` 12 (단독 0.0698) |
| `fileorder` | Ordering Artifact: `train_reviews.jsonl`에서 가까이 등장한 유저들의 구매 빈도 |
| `textsim` | 상품 텍스트 유사도. `source: tfidf`(로컬) 또는 `emb`(kaggle/에서 만든 임베딩) |
| `reviewsim` | 리뷰 본문 TF-IDF 아이템 유사도 (단독 0.0319, 상품 텍스트보다 강함). blend에는 넣지 않고 같은 계산을 재정렬 feature(`--extra rv`)로 쓴다 |
| `affinity` | 유저의 브랜드/카테고리 분포 x 인기도 |
| `itemknn`, `rp3beta`, `poscooc`, `alive` | item 유사도 / 파일 위치 유사도 / 활동 기간 필터 (`poscooc`, `alive`, `rp3beta`는 효과 없음) |
| `precomputed` | kaggle/lightgcn_gpu.py가 GPU로 학습한 임베딩 |

새 모델 추가: `src/models/base.py`의 `Recommender`를 상속해 `_fit`, `score`를 구현하고 `src/models/__init__.py`의 `build_model`에 등록.

## Structure

```
configs/          실험별 hyperparameter (tune/: blend 가중치 탐색 spec)
data/raw/         대회 원본 (git 제외)
data/processed/   split, 메타데이터, 파일 순서 캐시
data/external/    kaggle/에서 받은 GPU 결과 (git 제외)
docs/             실험 문서 (개선안_01, 개선 계획_02), 대회 공지사항·대회설명·데이터설명
kaggle/           Kaggle GPU용 스크립트 (LightGCN, 텍스트·이미지 임베딩)
scripts/          tune_blend.py (blend 가중치 탐색), rerank2.py (재정렬, data/processed/rerank/에 split별 feature 캐시),
                  rerank_ens.py (재정렬 앙상블), rerank_probe.py (새 feature 빠른 측정)
notebooks/        EDA
src/
  data.py         로드, id <-> index 매핑, interaction matrix
  features.py     메타데이터, 리뷰 파일의 유저 등장 순서
  split.py        로컬 validation split
  metrics.py      Recall@K (대회 정의)
  models/         Popular, ItemKNN, EASE, LightGCN, blend component들
  train.py        validation 실험
  predict.py      전체 재학습 + submission 생성
  validate_sub.py submission 포맷 검사
  experiments.py  experiments.csv 기록/조회
outputs/runs/         run별 config.yaml, metrics.json
outputs/submissions/  제출 csv (git 제외). 제출 기록과 이름 규칙은 outputs/submissions/README.md
experiments.csv       전체 실험 기록 (local score, public LB)
```
