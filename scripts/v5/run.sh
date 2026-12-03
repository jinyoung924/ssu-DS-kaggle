#!/usr/bin/env bash
# #20 (LB 0.08507) 전체 과정. 저장소 루트에서: bash scripts/v5/run.sh
# 16GB RAM 노트북에서 약 5시간. 중간 데이터는 data/processed/rerank_v5/에 생긴다 (디스크 약 10GB 필요).
set -e
PY=${PY:-.venv/Scripts/python.exe}
W=${V5_DIR:-data/processed/rerank_v5}
V=scripts/v5

# 1) 후보 200개와 feature. 첫 split 3개로 1차 모델을 학습해 80개로 줄인다
$PY -u $V/build5.py c200 200 42,1,2
$PY -u $V/prune.py train c200 42,1,2
$PY -u $V/prune.py prune c200 c80 80 42,1,2
rm -f $W/c200/s42_F.npy $W/c200/s1_F.npy $W/c200/s2_F.npy $W/c200/x_*_s42.npy $W/c200/x_*_s1.npy $W/c200/x_*_s2.npy

# 2) 나머지 split과 테스트용(full). 80개로 줄인 뒤 큰 파일은 지운다
for s in 3 4 5 full 6 7; do
  $PY -u $V/build5.py c200 200 $s
  $PY -u $V/prune.py prune c200 c80 80 $s
  rm -f $W/c200/s${s}_F.npy $W/c200/x_*_s${s}.npy
done
$PY $V/fix_shift.py c80

# 3) 2차 모델 5번 학습 (유저 4묶음). 학습 횟수 300은 첫 번째 학습에서 고른 값이다
export SPL=42,1,2,3,4,5,6,7
DROP=pre,pre_rank,pre_vs20,pre_vs1,pre_soft,c2_spread
PARAMS='{"min_data_in_leaf":3000,"lambdarank_truncation_level":60}'
$PY -u $V/rr.py --name fin --dir c80 --rounds 450 --seed 0 --drop $DROP --params "$PARAMS"
for b in 1 2 3 4; do
  $PY -u $V/rr.py --name fin --dir c80 --rounds 300 --seed $b --drop $DROP --params "$PARAMS"
done

# 4) 5번 평균으로 제출 파일
DROPF=$DROP $PY $V/submit.py c80 fin 0,1,2,3,4 300 submit outputs/submissions/rerank_v5_cand200_5bags.csv
