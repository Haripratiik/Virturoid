"""Learn a skill from words with no hints: the LLM's own score of each imagined try, over the whole command.

The LLM names the known skill to start from and writes score(m) over the
motion record (tools/imagine_rec.motion). The search: cross-entropy over the burst's seven numbers (rt_skills.SPACE)
AND the footfall offsets of three legs against the front left one (which legs move together), from the parent's
values; every candidate tried on run-up errors drawn as the learner's; a candidate's value = the mean over its tries
of crossed x score(m) (the score clipped to 0..1; a score that raises counts 0). Nothing of the registered hop check
enters the search: the best candidate and the final mean are tried on 16 fresh run-up errors (the same 16 as
tools/hoptest.py's per body and width) and only then JUDGED by it (imagine_rec.judge).

usage: python tools/wordlearn.py CHECK.json OUT.jsonl --bodies 6125,... --widths 0.15,0.45 [--pool N] [--pop 64]"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import imagine_rec as R  # noqa: E402
import rt_skills as K  # noqa: E402

PERT = (0.08, 0.05, math.radians(4.0))
N_VAL = 16
SAFE = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
        for n in ("abs", "min", "max", "len", "sum", "any", "all", "sorted", "range", "enumerate", "zip", "float",
                  "int", "bool", "list", "dict", "tuple", "round", "isinstance", "reversed", "map", "filter",
                  "ValueError", "ZeroDivisionError", "Exception", "KeyError", "IndexError", "TypeError")}


def _only_math(name, *args, **kw):
    """The brief allows the math module (and says it is already available), so `import math` must work; nothing else."""
    if name == "math":
        return math
    raise ImportError(f"only math may be imported, not {name}")


SAFE["__import__"] = _only_math
_SCORE = None


def load_score(src):
    g = {"__builtins__": SAFE, "math": math}
    exec(compile(src, "<llm score>", "exec"), g)          # noqa: S102  (the LLM's code, read before the run)
    assert callable(g.get("score")), "the check defines no score(m)"
    return g["score"]


PART_FLOOR = 0.1   # each part of the score is counted between 0.1 and 1, then multiplied

_PARTS_WRAP = """


def score(m):
    _v = parts(m)
    if not _v:
        return 0.0
    _p = 1.0
    for _k in _v:
        _x = float(_v[_k])
        _x = 0.0 if _x != _x else min(1.0, max(0.0, _x))
        _p *= {floor} + (1.0 - {floor}) * _x
    return _p
"""


def check_src(ck):
    """The score source of a check: its own score(m), or (a parts check, wordhop3) the product of its parts, each mapped
    from 0..1 to PART_FLOOR..1. The LLM's code is used unchanged; the wrapper is appended after it."""
    if "parts" in ck:
        return ck["parts"] + _PARTS_WRAP.format(floor=PART_FLOOR)
    return ck["score"]


def _init(src):
    global _SCORE
    _SCORE = load_score(src)


def _work(a):
    seed, spec, width, dx, dy, dh = a
    try:
        rec = R.imagine_rec(seed, spec, width, dx, dy, dh)
        mo = R.motion(rec)
        mo["burst_end"] = round(float(spec["T_b"]), 3)
        try:
            s = float(_SCORE(mo))
            s = 0.0 if not math.isfinite(s) else min(1.0, max(0.0, s))
            err = None
        except Exception as ex:  # noqa: BLE001
            s, err = 0.0, repr(ex)[:60]
        j = R.judge(rec)
        return {"ok": bool(rec["verdict"]["ok"]), "fell": bool(rec["verdict"]["fell"]), "score": s, "err": err,
                "hop": j["hop"], "sync": j["sync"], "flight": j["flight"], "deep_cm": j["deep_cm"],
                "rise_cm": j.get("rise_cm")}
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "fell": False, "score": 0.0, "err": f"sim {ex!r}"[:60], "hop": False, "sync": None,
                "flight": 0.0, "deep_cm": 0.0, "rise_cm": None}


def value(rs):
    return float(np.mean([r["score"] if r["ok"] else 0.0 for r in rs]))


def spec_of(parent, x, o, keys):
    s = K.base_spec(parent)
    s.update({k: float(v) for k, v in zip(keys, x)})
    s["offs"] = [0.0] + [float(v) % 1.0 for v in o]
    s["name"] = "cand"
    return s


def summarize(rs):
    sy = [r["sync"] for r in rs if r["sync"] is not None]
    return {"n": len(rs), "value": round(value(rs), 3), "llm_pass": int(sum(r["ok"] and r["score"] >= 0.5 for r in rs)),
            "hop": int(sum(r["hop"] for r in rs)), "crossed": int(sum(r["ok"] for r in rs)),
            "fell": int(sum(r["fell"] for r in rs)), "sync_med": round(float(np.median(sy)), 3) if sy else None,
            "flight_med": round(float(np.median([r["flight"] for r in rs])), 3),
            "flight_max": round(float(max(r["flight"] for r in rs)), 3),
            "errors": int(sum(r["err"] is not None for r in rs))}


def search(parent, seed, width, pool, pop, iters, n_pert, rng, say, tag):
    keys = [k for k, _, _ in K.SPACE]
    lo = np.asarray([lv for _, lv, _ in K.SPACE])
    hi = np.asarray([hv for _, _, hv in K.SPACE])
    base = K.base_spec(parent)
    mu = np.clip(np.asarray([base[k] for k in keys], float), lo, hi)
    sd = 0.25 * (hi - lo)
    mu_o = np.asarray(K.GAITS[base["gait_b"]][1:], float)
    sd_o = np.full(3, 0.3)
    best = (-1e9, None)
    hist = []
    n_el = max(4, pop // 5)
    for it in range(iters):
        X = np.clip(mu + sd * rng.standard_normal((pop, len(keys))), lo, hi)
        O = (mu_o + sd_o * rng.standard_normal((pop, 3))) % 1.0
        starts = [tuple(rng.uniform(-v, v) for v in PERT) for _ in range(n_pert)]
        specs = [spec_of(parent, X[i], O[i], keys) for i in range(pop)]
        res = pool.map(_work, [(seed, s, width, *st) for s in specs for st in starts])
        sc = np.asarray([value(res[i * n_pert:(i + 1) * n_pert]) for i in range(pop)])
        order = np.argsort(-sc)
        el = order[:n_el]
        if sc[order[0]] >= best[0]:
            best = (float(sc[order[0]]), specs[order[0]])
        mu = 0.7 * X[el].mean(0) + 0.3 * mu
        sd = np.maximum(0.7 * X[el].std(0) + 0.3 * sd, 0.02 * (hi - lo))
        ang = 2 * math.pi * O[el]
        mu_o = (np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) / (2 * math.pi)) % 1.0
        R_ = np.hypot(np.sin(ang).mean(0), np.cos(ang).mean(0))
        sd_o = np.clip(np.sqrt(-2 * np.log(np.clip(R_, 1e-6, 1.0))) / (2 * math.pi), 0.03, 0.35)
        top = res[order[0] * n_pert:(order[0] + 1) * n_pert]
        hist.append({"it": it, "best": round(float(sc[order[0]]), 3), "mean": round(float(sc.mean()), 3),
                     "best_hop": int(sum(r["hop"] for r in top)), "pop_hop": round(float(np.mean([r["hop"] for r in res])), 3),
                     "errors": int(sum(r["err"] is not None for r in res))})
        say(f"{tag} {seed} w{width:.2f} it {it}: best {sc[order[0]]:.3f} mean {sc.mean():.3f} (judge: best's hops "
            f"{hist[-1]['best_hop']}/{n_pert}, population {hist[-1]['pop_hop']:.3f}) offs {np.round(mu_o, 2).tolist()}"
            + (f" score errors {hist[-1]['errors']}" if hist[-1]["errors"] else ""))
    return best, spec_of(parent, mu, mu_o, keys), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check")
    ap.add_argument("out")
    ap.add_argument("--bodies", default="6125,6131,6154,6157,6158")
    ap.add_argument("--widths", default="0.15,0.45")
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--n-pert", type=int, default=4)
    a = ap.parse_args()
    ck = json.load(open(a.check, encoding="utf-8"))
    parent, src = ck["parent"], check_src(ck)
    assert parent in K.BASE, f"unknown parent {parent}"
    load_score(src)                                         # compiles here before any search
    tag = os.path.splitext(os.path.basename(a.check))[0]
    t0 = time.time()

    def say(*x):
        print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    say(f"{tag}: parent {parent}; why: {ck.get('why', '')}")
    pool = mp.Pool(a.pool, initializer=_init, initargs=(src,))
    for seed in [int(v) for v in a.bodies.split(",")]:
        for width in [float(v) for v in a.widths.split(",")]:
            rng = np.random.default_rng(seed * 1000 + int(width * 100) + 7)
            best, mean_spec, hist = search(parent, seed, width, pool, a.pop, a.iters, a.n_pert, rng, say, tag)
            vr = np.random.default_rng(seed * 7 + int(width * 100))          # hoptest's validation starts
            vst = [tuple(vr.uniform(-v, v) for v in PERT) for _ in range(N_VAL)]
            row = {"check": tag, "parent": parent, "body": seed, "width": width, "hist": hist,
                   "best_spec": best[1], "mean_spec": mean_spec}
            for nm, sp in (("best", best[1]), ("mean", mean_spec)):
                rs = pool.map(_work, [(seed, sp, width, *st) for st in vst])
                row[nm] = summarize(rs)
                row[nm + "_tries"] = rs
                say(f"VAL {tag} {seed} w{width:.2f} {nm}: LLM passes {row[nm]['llm_pass']}/{N_VAL} (value "
                    f"{row[nm]['value']}), JUDGE hops {row[nm]['hop']}/{N_VAL}, crossed {row[nm]['crossed']}, fell "
                    f"{row[nm]['fell']}, hind sync median {row[nm]['sync_med']} s, flight median {row[nm]['flight_med']}"
                    f" s (max {row[nm]['flight_max']}), offs {[round(v, 2) for v in sp['offs']]}")
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    pool.close()
    say("DONE")


if __name__ == "__main__":
    main()
