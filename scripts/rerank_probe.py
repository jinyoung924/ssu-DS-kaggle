"""새 feature 묶음의 '남는 정보' 빠른 측정 (docs/개선안_03.md 12-2). 본 시험(3-split, 약 50분) 전에 거르는 용도.

재정렬 run의 out-of-fold 점수를 LightGBM 시작점(init_score)으로 두고, 그 run 순위(단조 감소 제약) + 새 묶음만으로
보정을 배운다. 새 feature가 없으면 run 순서 그대로가 기준이 된다.
평가 split e마다 나머지 split으로 학습하고(유저 2묶음 교차, 학습 유저 15%로 early stopping), 상위 50개 후보만 쓴다.

  python -m scripts.rerank_probe --config configs/rerank_v4.yaml --run 1129-122609_rerank2_N100 --groups tk,pl,mf,nbs
  # 측정기 검증: 효과를 아는 묶음을 그 묶음이 없는 run 위에서 잰다 (rv: 본 시험 +0.0015 -> 이 측정 +0.00046)
  python -m scripts.rerank_probe --config configs/rerank_v3.yaml --run 1129-045653_rerank2_N100 --seeds 1 2 --groups rv

이 측정은 본 시험보다 약 1/3로 작게 잰다 (학습 데이터가 적고 기존 feature와의 조합을 못 쓴다). 채택 판단은 본 시험으로 한다.
"""
import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from scripts.rerank2 import CACHE, FEAT_V, extra_block
from src import data

PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[20], learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=500, feature_fraction=1.0, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
              verbose=-1, num_threads=8, seed=0)


def pred_path(run, s):
    p = CACHE / f"pred_{run}_eval.npy"
    return p if s == 42 and p.exists() else CACHE / f"pred_{run}_eval_s{s}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="기준 재정렬 run id (평가 split마다 pred_<run>_eval*.npy가 있어야 함)")
    ap.add_argument("--groups", required=True, help="쉼표 구분 (rerank2.EXTRA_FN 이름)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--drop", default="pl1_max,pl5_max")
    args = ap.parse_args()
    tag, N, T = Path(args.config).stem, 100, args.top
    groups, drop = args.groups.split(","), set(args.drop.split(","))
    df = data.load_train()
    enc = data.Encoder(df, data.load_test_users())

    S = {}
    for s in args.seeds:
        z = np.load(CACHE / f"{tag}_N{N}_f{FEAT_V}_s{s}.npz", allow_pickle=True)
        cand, y, users, gt_n = z["cand"], z["y"], z["users"], z["gt_n"]
        pred = np.load(pred_path(args.run, s)).reshape(-1, N)
        top = np.argsort(-pred, axis=1, kind="stable")[:, :T]
        blocks = {}
        for g in groups:
            Fx, nx = extra_block([g], tag, s, N, df, enc, cand, users)
            keep = [j for j, n in enumerate(nx) if n not in drop]
            blocks[g] = np.take_along_axis(Fx.reshape(len(users), N, -1)[:, :, keep], top[:, :, None], axis=1)
        S[s] = dict(rank=np.broadcast_to(np.arange(T, dtype=np.float32), top.shape)[:, :, None].copy(),
                    blocks=blocks, y=np.take_along_axis(y, top, axis=1), den=np.minimum(gt_n, 20).sum(),
                    init=np.take_along_axis(pred, top, axis=1).astype(np.float64), users=users)
    assert all((S[s]["users"] == S[args.seeds[0]]["users"]).all() for s in args.seeds)
    fold = np.random.default_rng(0).integers(0, 2, len(S[args.seeds[0]]["users"]))
    arms = ["base"] + groups + (["all"] if len(groups) > 1 else [])

    def feats(s, arm):
        gs = [] if arm == "base" else (groups if arm == "all" else [arm])
        return np.concatenate([S[s]["rank"]] + [S[s]["blocks"][g] for g in gs], axis=2)

    def hits(arm, e):
        score = np.zeros(S[e]["y"].shape)
        for k in (0, 1):
            Fs, ys, inits = [], [], []
            for s in args.seeds:
                if s == e:
                    continue
                u = np.flatnonzero((fold == k) & (S[s]["y"].sum(axis=1) > 0))
                Fa = feats(s, arm)[u]
                Fs.append(Fa.reshape(-1, Fa.shape[2]))
                ys.append(S[s]["y"][u].ravel())
                inits.append(S[s]["init"][u].ravel())
            Fa, ya, ia = np.vstack(Fs), np.concatenate(ys), np.concatenate(inits)
            n_g = len(ya) // T
            g_val = np.random.default_rng(1).random(n_g) < 0.15
            r_val = np.repeat(g_val, T)
            ds = lgb.Dataset(Fa[~r_val], ya[~r_val], group=[T] * int((~g_val).sum()), init_score=ia[~r_val])
            dv = lgb.Dataset(Fa[r_val], ya[r_val], group=[T] * int(g_val.sum()), init_score=ia[r_val], reference=ds)
            m = lgb.train({**PARAMS, "monotone_constraints": [-1] + [0] * (Fa.shape[1] - 1)}, ds,
                          num_boost_round=600, valid_sets=[dv], callbacks=[lgb.early_stopping(30, verbose=False)])
            te = np.flatnonzero(fold != k)
            Fe = feats(e, arm)[te]
            score[te] = S[e]["init"][te] + m.predict(Fe.reshape(-1, Fe.shape[2]), raw_score=True).reshape(-1, T)
        order = np.argsort(-score, axis=1, kind="stable")[:, :20]
        return np.take_along_axis(S[e]["y"], order, axis=1).sum(axis=1)

    H = {}
    for e in args.seeds:
        t0 = time.time()
        H[e] = {a: hits(a, e) for a in arms}
        print(f"seed {e}: " + " | ".join(f"{a} {h.sum() / S[e]['den']:.5f}" for a, h in H[e].items())
              + f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"\n== {len(args.seeds)} split 평균: 묶음 - 기준 (기준 = {args.run} 순서) ==")
    for a in arms[1:]:
        ds = [((H[e][a] - H[e]["base"]).astype(np.float64), S[e]["den"]) for e in args.seeds]
        per = [d.sum() / den for d, den in ds]
        m = float(np.mean(per))
        se = np.sqrt(sum((d.std() * np.sqrt(len(d)) / den) ** 2 for d, den in ds)) / len(ds)
        print(f"{a:>5}: {m:+.5f} ± {se:.5f} (z {m / se:+.2f}) | " + " ".join(f"{p:+.5f}" for p in per))


if __name__ == "__main__":
    main()
