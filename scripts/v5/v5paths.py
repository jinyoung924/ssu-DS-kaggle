"""작업 폴더와 import 경로. 중간 데이터는 data/processed/rerank_v5/에 둔다 (git에 올리지 않음). V5_DIR로 바꿀 수 있다."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
WORK = Path(os.environ.get("V5_DIR", ROOT / "data" / "processed" / "rerank_v5"))
