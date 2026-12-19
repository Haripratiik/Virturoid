"""Tune a program's free numbers in imagination, scored by a check written from words. Nothing here knows any action.

Cross-entropy search: each round draws POP candidates around the mean (round 0's first candidate is the program's
own values; every later round's first is the current mean), tries each from the same TRIES start offsets (dx, dy
uniform +-3 cm, heading +-3 degrees, new each round), and moves the mean and spread to the best ELITE. A try that
falls scores 0. The best candidate seen and the final mean are then tried on VAL fresh starts (their own seed
stream) and the higher mean score is the chosen program. Writes OUT/search.jsonl, OUT/chosen.json (plain numbers),
OUT/summary.txt (for the planner), OUT/val.json (the chosen program's fresh tries: score, fall, why per try) and
OUT/val_q.npz (qpos per frame of the chosen program's median and best fresh tries, for tools/gen_strip.py).
v2: --seed-from A.json,B.json (earlier chosen programs, e.g. the other body's or this body's last round): where an
earlier program has a number at the same place as one of this program's free numbers, round 0 also tries those
values (one extra candidate per earlier program, the rest at this program's own first guesses).

usage: python tools/gen_search.py --body B --room ROOM.json --prog PROG.json --check CHECK.py --out DIR
       [--pop 40] [--elite 8] [--iters 12] [--tries 3] [--val 16] [--workers 6] [--seed 1] [--seed-from A,B]"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (HERE, os.path.join(HERE, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
import gen_core as G  # noqa: E402
import gen_check as C  # noqa: E402

DX, DH = 0.03, 3.0
_W = {}


def _init(body, room, prog, src):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _W.update(body=body, room=room, prog=prog, fn=C.load(src))


def _try(a):
    xs, start, full = a
    rec = G.run(_W["body"], _W["room"], _W["prog"], start=start, xs=xs, keep_q=full)
    v, err = C.value(_W["fn"], rec)
    out = {"v": v, "fell": rec["fell"], "why": rec["why"], "err": err}
    if full:
        out["rec"] = rec
    return out


def check_ranges(prog):
    """Each free number at both ends of its range, the others at their init: a range that crosses a limit is reported
    before the search instead of failing inside it."""
    fp = G.free_params(prog)
    base = [f[3] for f in fp]
    for i, (path, lo, hi, _) in enumerate(fp):
        name = ".".join(str(p) for p in path)
        for end, v in (("low", lo), ("high", hi)):
            x = list(base)
            x[i] = v
            try:
                G.check_program(G.concrete(prog, x))
            except ValueError as e:
                raise ValueError(f"{e} (with {name} at {v:g}, the {end} end of its range)") from None


def starts(rng, n):
    return [(float(rng.uniform(-DX, DX)), float(rng.uniform(-DX, DX)), float(rng.uniform(-DH, DH))) for _ in range(n)]


def describe(rec):
    """What one try did, in plain words and numbers (no judgement)."""
    t, tr = rec["t"], rec["trunk"]
    if not t:
        return "nothing was recorded"
    n = len(t)
    imin = min(range(n), key=lambda i: tr["z"][i])
    imax = max(range(n), key=lambda i: tr["z"][i])
    ipm = max(range(n), key=lambda i: tr["pitch"][i])
    out = [f"lasted {t[-1]:.1f} s" + (f" and FELL at {t[-1]:.1f} s ({rec['why']})" if rec["fell"] else ""),
           f"trunk centre height: {tr['z'][0]:.3f} m at the start, lowest {tr['z'][imin]:.3f} m at {t[imin]:.1f} s, "
           f"highest {tr['z'][imax]:.3f} m at {t[imax]:.1f} s, {tr['z'][-1]:.3f} m at the end; trunk top lowest "
           f"{min(tr['top']):.3f} m",
           f"pitch: highest {tr['pitch'][ipm]:+.0f} deg at {t[ipm]:.1f} s, lowest {min(tr['pitch']):+.0f} deg; "
           f"largest roll {max(abs(v) for v in tr['roll']):.0f} deg",
           f"trunk centre: ended at x {tr['x'][-1]:+.2f}, y {tr['y'][-1]:+.2f} m facing {tr['yaw'][-1]:+.0f} deg; "
           f"x ranged {min(tr['x']):+.2f} to {max(tr['x']):+.2f}, y {min(tr['y']):+.2f} to {max(tr['y']):+.2f}"]
    dur = {}
    for fr in rec["contacts"]:
        for p, q in fr:
            dur[(p, q)] = dur.get((p, q), 0) + 1
    by = {}
    for (p, q), k in sorted(dur.items()):
        by.setdefault(p, []).append(f"{q} {k * rec['dt']:.1f} s")
    out.append("touching (total time): " + ("; ".join(f"{p}: {', '.join(v)}" for p, v in by.items()) or "nothing"))
    four = sum(1 for fr in rec["contacts"] if {"FL", "FR", "HL", "HR"} <= {p for p, q in fr if q == "floor"})
    hind = sum(1 for fr in rec["contacts"] if {p for p, q in fr if q == "floor"} == {"HL", "HR"})
    out.append(f"all four feet on the floor {four * rec['dt']:.1f} s; only the two hind feet on the floor "
               f"{hind * rec['dt']:.1f} s")
    for nm, ob in rec["objects"].items():
        moved = math.dist((ob["x"][0], ob["y"][0], ob["z"][0]), (ob["x"][-1], ob["y"][-1], ob["z"][-1]))
        s = (f"{nm}: ({ob['x'][0]:+.2f}, {ob['y'][0]:+.2f}, {ob['z'][0]:.2f}) -> ({ob['x'][-1]:+.2f}, "
             f"{ob['y'][-1]:+.2f}, {ob['z'][-1]:.2f})" + (" (did not move)" if moved < 0.005 else ""))
        if ob.get("q"):
            s += f", joint value highest {max(ob['q'])}, at the end {ob['q'][-1]}"
        out.append(s)
    return "\n  ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", type=int, required=True)
    ap.add_argument("--room", required=True)
    ap.add_argument("--prog", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--elite", type=int, default=8)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--val", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seed-from", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    room = json.load(open(a.room, encoding="utf-8"))
    src = open(a.check, encoding="utf-8").read()
    summ = [f"SEARCH on body {a.body}"]
    try:
        prog = json.load(open(a.prog, encoding="utf-8"))
        G.check_program(prog)
        check_ranges(prog)
        C.load(src)
    except Exception as e:  # noqa: BLE001 - reported to the planner as is
        summ.append(f"could not start: {type(e).__name__}: {e}")
        open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8").write("\n".join(summ) + "\n")
        print("\n".join(summ))
        return
    fp = G.free_params(prog)
    lo = np.asarray([f[1] for f in fp])
    hi = np.asarray([f[2] for f in fp])
    mean = np.asarray([f[3] for f in fp])
    std = (hi - lo) / 4.0
    floor = (hi - lo) / 50.0
    seeds = []
    for sp in [v for v in a.seed_from.split(",") if v]:
        if not os.path.exists(sp):
            continue
        old = json.load(open(sp, encoding="utf-8"))
        x, hit = mean.copy(), 0
        for i, (path, lo_i, hi_i, _) in enumerate(fp):
            node = old
            try:
                for key in path:
                    node = node[key]
            except (KeyError, IndexError, TypeError):
                continue
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                x[i] = min(hi_i, max(lo_i, float(node)))
                hit += 1
        if hit:
            seeds.append((x, hit))
    rng = np.random.default_rng(a.seed * 1000 + a.body)
    pool = mp.Pool(a.workers, initializer=_init, initargs=(a.body, room, prog, src))
    log = open(os.path.join(a.out, "search.jsonl"), "w", encoding="utf-8")
    best_v, best_x, best_round = -1.0, mean.copy(), 0
    t0 = time.time()
    errs = []
    rounds = a.iters if len(fp) else 1
    for it in range(rounds):
        st = starts(rng, a.tries)
        if len(fp):
            X = np.clip(mean + std * rng.standard_normal((a.pop, len(fp))), lo, hi)
            X[0] = mean
            if it == 0:
                for j, (x, _) in enumerate(seeds[:a.pop - 1]):
                    X[1 + j] = x
        else:
            X = np.zeros((1, 0))
        jobs = [(list(x), s, False) for x in X for s in st]
        res = pool.map(_try, jobs, chunksize=2)
        vals = np.asarray([np.mean([r["v"] for r in res[i * a.tries:(i + 1) * a.tries]]) for i in range(len(X))])
        falls = sum(r["fell"] for r in res)
        errs += [r["err"] for r in res if r["err"]]
        order = np.argsort(-vals)
        if vals[order[0]] > best_v:
            best_v, best_x, best_round = float(vals[order[0]]), X[order[0]].copy(), it
        if len(fp):
            el = X[order[:a.elite]]
            mean = el.mean(axis=0)
            std = np.maximum(el.std(axis=0), floor)
        log.write(json.dumps({"round": it, "best": round(float(vals[order[0]]), 4), "median": round(float(np.median(vals)), 4),
                              "mean_cand": round(float(vals[0]), 4), "falls": falls, "tries": len(res),
                              "s": round(time.time() - t0, 1)}) + "\n")
        log.flush()
        print(f"round {it}: best {vals[order[0]]:.3f} median {np.median(vals):.3f} falls {falls}/{len(res)} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if best_v >= 0.98 and it >= 2:
            break
    vrng = np.random.default_rng(a.seed * 1000 + a.body + 10007)
    vst = starts(vrng, a.val)
    cands = [("best", best_x)] + ([("mean", mean)] if len(fp) else [])
    scored = []
    for tag, x in cands:
        rs = pool.map(_try, [(list(x), s, True) for s in vst], chunksize=1)
        scored.append((float(np.mean([r["v"] for r in rs])), tag, x, rs))
    pool.close()
    scored.sort(key=lambda z: -z[0])
    vmean, tag, x, rs = scored[0]
    chosen = G.concrete(prog, list(x))
    chosen["_search"] = {"body": a.body, "picked": tag, "val_mean": round(vmean, 4), "best_round_value": round(best_v, 4)}
    json.dump(chosen, open(os.path.join(a.out, "chosen.json"), "w", encoding="utf-8"), indent=1)
    vs = [r["v"] for r in rs]
    nf = sum(r["fell"] for r in rs)
    whys = sorted({r["why"] for r in rs if r["fell"]})
    json.dump([{"start": s, "v": r["v"], "fell": r["fell"], "why": r["why"], "err": r["err"]} for s, r in zip(vst, rs)],
              open(os.path.join(a.out, "val.json"), "w", encoding="utf-8"), indent=0)
    med_i = sorted(range(len(vs)), key=lambda i: vs[i])[len(vs) // 2]
    best_i = max(range(len(vs)), key=lambda i: vs[i])
    np.savez_compressed(os.path.join(a.out, "val_q.npz"), median=rs[med_i]["rec"]["q"], best=rs[best_i]["rec"]["q"],
                        median_score=vs[med_i], best_score=vs[best_i])
    summ.append(f"{len(fp)} free numbers; {it + 1} rounds of {len(X)} candidates x {a.tries} imagined tries "
                f"({time.time() - t0:.0f} s). Best imagined value {best_v:.2f} (round {best_round})."
                + (f" Round 0 also tried {len(seeds)} earlier answer(s) from this task (setting "
                   f"{' and '.join(str(h) for _, h in seeds)} of the {len(fp)} free numbers)." if seeds else ""))
    summ.append(f"The chosen program ({tag}) on {a.val} fresh imagined tries: check mean {vmean:.2f} (lowest "
                f"{min(vs):.2f}, median {sorted(vs)[len(vs) // 2]:.2f}, highest {max(vs):.2f}); {nf} of {a.val} fell"
                + (f" ({'; '.join(whys)})" if whys else "") + ".")
    allerr = errs + [r["err"] for r in rs if r["err"]]
    if allerr:
        summ.append(f"Your check raised an error in {len(allerr)} tries; the first: {allerr[0]}")
    if fp:
        summ.append("The chosen numbers: " + "; ".join(
            f"{'.'.join(str(k) for k in f[0])} = {x[i]:.3f} (range {f[1]:g} to {f[2]:g})" for i, f in enumerate(fp)))
    summ.append(f"What the median try (check score {vs[med_i]:.2f}) did:\n  " + describe(rs[med_i]["rec"]))
    if best_i != med_i:
        summ.append(f"What the best try (check score {vs[best_i]:.2f}) did:\n  " + describe(rs[best_i]["rec"]))
    open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8").write("\n".join(summ) + "\n")
    print("\n".join(summ))


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:   # e.g. numbers tried together during the search broke a program limit (each range's ends pass)
        out = sys.argv[sys.argv.index("--out") + 1]
        body = sys.argv[sys.argv.index("--body") + 1]
        summ = [f"SEARCH on body {body}", f"could not finish: ValueError: {e} (raised by numbers tried during the search)"]
        open(os.path.join(out, "summary.txt"), "w", encoding="utf-8").write("\n".join(summ) + "\n")
        print("\n".join(summ))
