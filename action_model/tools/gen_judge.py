"""Judge a chosen program with the frozen referee (heldout/set_*/referees.py, written by a separate agent from the
actions' words): TRIES tries in the true room from fresh start offsets (dx, dy uniform +-3 cm, heading +-3 degrees)
on a seed stream the search never uses. Writes OUT/judge.json and OUT/judge_q.npz (qpos per frame, for rendering).

usage: python tools/gen_judge.py --body B --task K --prog chosen.json --out DIR [--tries 16] [--workers 6] [--seed 1]"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(HERE, os.environ.get("VRT_GEN", os.path.join("heldout", "set_a")))     # which held-out set
for p in (HERE, os.path.join(HERE, "tools"), GEN):
    if p not in sys.path:
        sys.path.insert(0, p)
import gen_core as G  # noqa: E402
import referees as RF  # noqa: E402

DX, DH = 0.03, 3.0
_W = {}


def _init(body, task, prog):
    _W.update(body=body, task=task, prog=prog)


def _try(start):
    rec = G.run(_W["body"], RF.ROOMS[_W["task"]], _W["prog"], start=start, keep_q=True)
    q = rec.pop("q")
    ok, why = RF.REFEREES[_W["task"]](rec)
    tr = rec["trunk"]
    return {"start": start, "pass": bool(ok), "reason": why, "fell": rec["fell"], "fell_why": rec["why"],
            "secs": rec["t"][-1] if rec["t"] else 0.0, "z_min": min(tr["z"]) if tr["z"] else None,
            "pitch_max": max(tr["pitch"]) if tr["pitch"] else None}, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", type=int, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--prog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tries", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prog = json.load(open(a.prog, encoding="utf-8"))
    prog.pop("_search", None)
    rng = np.random.default_rng(a.seed * 1000 + a.body + 20011)
    st = [(float(rng.uniform(-DX, DX)), float(rng.uniform(-DX, DX)), float(rng.uniform(-DH, DH)))
          for _ in range(a.tries)]
    with mp.Pool(a.workers, initializer=_init, initargs=(a.body, a.task, prog)) as pool:
        out = pool.map(_try, st, chunksize=1)
    rows = [r for r, _ in out]
    np.savez_compressed(os.path.join(a.out, "judge_q.npz"), **{f"t{i}": q for i, (_, q) in enumerate(out)})
    res = {"body": a.body, "task": a.task, "passes": sum(r["pass"] for r in rows), "tries": len(rows),
           "falls": sum(r["fell"] for r in rows), "rows": rows}
    json.dump(res, open(os.path.join(a.out, "judge.json"), "w", encoding="utf-8"), indent=1)
    print(f"task {a.task} body {a.body}: referee passes {res['passes']}/{res['tries']}, falls {res['falls']}")
    for r in rows:
        print(f"  {'PASS' if r['pass'] else 'fail'} fell={r['fell']} {r['reason']}")


if __name__ == "__main__":
    main()
