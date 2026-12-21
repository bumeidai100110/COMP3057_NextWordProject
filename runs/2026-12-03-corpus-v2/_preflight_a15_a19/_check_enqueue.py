from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

cur = json.loads((ROOT / "state" / "training_queue.json").read_text(encoding="utf-8"))["queue"]
scr = {e["id"]: e for e in json.loads((HERE / "scratch_queue.json").read_text(encoding="utf-8"))["queue"]}

ok = True
for e in cur:
    if e["id"] in scr:
        same = e["args"] == scr[e["id"]]["args"]
        ok = ok and same
        print(e["id"], "args match scratch:", same)

rec = json.loads((HERE / "enqueue_commands.json").read_text(encoding="utf-8"))
print("all match:", ok)
print("records:", len(rec["commands"]), "all ok:", all(c["enqueue_result"]["ok"] for c in rec["commands"]))
