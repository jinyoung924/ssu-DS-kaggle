"""여러 번 학습한 모델(같은 설정, 유저 나누기만 다름)의 점수를 평균한다.
python submit.py <폴더> <이름> <seed,...> <rounds> [eval|submit 출력경로]"""
import json, os, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from v5paths import WORK
D = WORK / sys.argv[1]; name = sys.argv[2]
seeds = [int(x) for x in sys.argv[3].split(",")]; R = int(sys.argv[4]); mode = sys.argv[5]
SPL = [int(x) for x in os.environ["SPL"].split(",")]; DROP = set(os.environ.get("DROPF", "").split(","))
M = {s: np.load(D / f"s{s}_meta.npz") for s in SPL}
P = [np.load(D / f"p_{name}_sd{b}.npz") for b in seeds]
def hits(p, s):
    h = np.zeros(40000, np.int16); y = M[s]["y"]
    h[M[s]["users"]] = np.take_along_axis(y, np.argsort(-p, 1, kind="stable")[:, :20], 1).sum(1); return h
for nb in range(1, len(seeds) + 1):
    print(f"{nb} bags @{R}:", round(float(np.mean([hits(sum(q[f"{R}_{s}"] for q in P[:nb]), s).sum() / float(M[s]["den"]) for s in SPL])), 5))
H = {s: hits(sum(q[f"{R}_{s}"] for q in P), s) for s in SPL}
print("per split:", " ".join(f"{s}:{H[s].sum()/float(M[s]['den']):.5f}" for s in SPL))
bp = WORK / "c100" / "h_base_sd0.npz"
if bp.exists():
    Z = np.load(bp); dif = [(H[s].astype(float) - Z[f"250_{s}"]) / float(M[s]["den"]) for s in SPL]; u = np.sum(dif, 0) / len(SPL)
    print(f"vs #19 방식 (1번 학습, 데이터 9개): {u.sum():+.5f} ± {u.std()*np.sqrt(len(u)):.5f}")
if mode == "submit":
    from src import data
    df = data.load_train(); tu_ids = data.load_test_users(); enc = data.Encoder(df, tu_ids)
    names = json.loads((D / "names.json").read_text()); keep = [j for j, n in enumerate(names) if n not in DROP]
    F = np.load(D / "sfull_F.npy", mmap_mode="r"); z = np.load(D / "sfull_meta.npz"); cand, users = z["cand"], z["users"]
    pred = np.zeros(cand.shape)
    for b in seeds:
        fold = np.random.default_rng(b).integers(0, 4, 40000)[users]
        for f in range(4):
            m = lgb.Booster(model_file=str(D / f"m_{name}_sd{b}_f{f}.txt")); assert m.feature_name() == [names[j] for j in keep]
            ur = np.flatnonzero(fold == f)
            for a in range(0, len(ur), 3000):
                r = ur[a:a + 3000]
                pred[r] += m.predict(np.asarray(F[r])[:, :, keep].reshape(len(r) * cand.shape[1], -1), num_iteration=R, raw_score=True).reshape(len(r), -1) / len(seeds)
    top = np.take_along_axis(cand, np.argsort(-pred, 1, kind="stable")[:, :20], 1); ids = enc.items.to_numpy()[top]
    rec = {int(u): " ".join(map(str, row)) for u, row in zip(enc.users.to_numpy()[users] if hasattr(enc.users, "to_numpy") else np.asarray(enc.users)[users], ids)}
    out = Path(sys.argv[6]); pd.DataFrame({"user_id": tu_ids, "item_id": [rec[int(u)] for u in tu_ids]}).to_csv(out, index=False)
    from src.validate_sub import check
    e = check(out, k=20); print("format", "OK" if not e else e)
