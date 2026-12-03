"""테스트용 데이터의 '구매자 성향' 숫자 두 개(pf_n, pf_pop)를 학습용과 같은 높이로 맞춘다.

테스트용은 train 전체로, 학습용은 train의 90%로 만들어서 두 숫자의 평균이 조금 높다. 그 차이만큼 뺀다 (한 번만).
python scripts/v5/fix_shift.py c80
"""
import json
import sys

import numpy as np
import pandas as pd

from v5paths import WORK
from src import data
from src.common import DEFAULTS
from src.split import get_split

D = WORK / sys.argv[1]
df = data.load_train()
enc = data.Encoder(df, data.load_test_users())


def means(tr):
    X = enc.matrix(tr).tocsr()
    X.data[:] = 1
    pop, un = np.asarray(X.sum(0)).ravel(), np.asarray(X.sum(1)).ravel()
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    return np.log1p(un).mean(), pd.Series(np.log1p(pop)[i]).groupby(u).mean().mean()


mark = D / "shift_done.txt"
if mark.exists():
    raise SystemExit("이미 보정함")
g = np.array([means(get_split(df, **{**DEFAULTS["split"], "seed": s})[0]) for s in (42, 1, 2)])
d = np.array(means(df)) - g.mean(0)
names = json.loads((D / "names.json").read_text())
F = np.load(D / "sfull_F.npy", mmap_mode="r+")
for n, x in (("pf_n", d[0]), ("pf_pop", d[1])):
    F[:, :, names.index(n)] -= x
F.flush()
mark.write_text(str(d))
print("pf_n, pf_pop 보정:", d.round(4))
