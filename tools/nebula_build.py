"""记忆海的只读快照。网页直接读取，命令行可用 --out 导出同一份 JSON。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from dh.memory_v2.nebula import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=ROOT / "data/xiaoxing.db")
    parser.add_argument("--out", default=ROOT / "data/nebula.json")
    args = parser.parse_args()
    Path(args.out).write_text(json.dumps(build(args.db), ensure_ascii=False), encoding="utf8")
