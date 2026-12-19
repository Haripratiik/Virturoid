"""Build a motion corpus: compose legged bodies offline, find each one a crawl operating point, and record clips.

Phase 0 of docs/joint_token_action_model_plan.md. Every clip is recorded through the export harness
(``motion_recorder``), so its verdict is the one a shipped controller would get.

For each prompt: compose the body (no LLM), take its verified crawl program from ``extract_crawl_gait_params``,
and if there is none, run a short CEM gait search and try again. A body with no credible program still gets
recorded at its default crawl, labelled with the verdict it earned: motion data, not a walk. Each body is recorded
at its program and at six variants (frequency, hip and knee amplitude, each scaled down and up), so a body
contributes walks, near-walks and failures from the same controller family.

Usage::

    python scripts/build_motion_corpus.py --root build/trajectories/crawl_v1

The flywheel bank is never written: VIRTUROID_MEMORY_DIR is pointed at a fresh scratch directory before anything
from virturoid is imported, unless the caller already set it, and the script refuses to run against the real bank.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROMPTS = [
    "a dog", "a cat", "a horse", "a cheetah", "a lizard", "a goat", "a bear", "a wolf", "a deer", "a tortoise",
    "a salamander", "a giraffe", "a fox", "a pig", "a camel", "a gecko", "a crocodile", "a badger",
    "a four-legged robot with long legs", "a small four-legged robot", "a heavy four-legged robot",
    "a four-legged walking robot", "a long-bodied quadruped",
    "a spider", "a crab", "a scorpion", "a six-legged hexapod robot", "an eight-legged robot",
    "a hexapod with short legs", "a tiny six-legged walker", "a large hexapod robot", "a frog", "a stick insect",
    "a centipede robot",
]

#: (field, factor) program variants recorded for every body, after the program itself.
VARIANTS = [("frequency_hz", 0.8), ("frequency_hz", 1.25), ("hip_amp", 0.75), ("hip_amp", 1.2),
            ("knee_amp", 0.75), ("knee_amp", 1.2)]


def _sandbox_memory() -> str:
    conventional = (ROOT / "build" / "memory").resolve()
    chosen = os.environ.get("VIRTUROID_MEMORY_DIR")
    if chosen and Path(chosen).resolve() == conventional:
        sys.exit("refusing to run with VIRTUROID_MEMORY_DIR pointed at the real bank (build/memory)")
    if not chosen:
        chosen = tempfile.mkdtemp(prefix="virturoid_corpus_memory_")
        os.environ["VIRTUROID_MEMORY_DIR"] = chosen
    return chosen


def _program_for(gene, *, search: bool, seed: int) -> tuple[dict | None, str]:
    from virturoid.services.morph_policy import crawl_gait_rollout, extract_crawl_gait_params
    plan = extract_crawl_gait_params(gene)
    if plan:
        return plan, "verified:" + str(plan.get("operating_point_source"))
    if search:
        from virturoid.services.gait_search import search_gait
        res = search_gait(gene, generations=6, pop=16, steps=1200, seed=seed, workers=1, stop_on_credible=True)
        if res.best_credible:
            md = dict(gene.metadata or {})
            md["gait_params"] = {k: float(v) for k, v in res.best_params.items()}
            gene.metadata = md
            plan = extract_crawl_gait_params(gene)
            if plan:
                return plan, "verified:searched"
    r = crawl_gait_rollout(gene, steps=1200, return_control_plan=True)
    plan = r.get("control_plan") or {}
    if plan.get("exportable"):
        return plan, "unverified:default"
    return None, "no exportable crawl program"


def _one_body(job: dict) -> dict:
    """Runs in a worker process. Returns the gene and every clip recorded on it."""
    from virturoid.services.morphology_composer import compose_robot
    from virturoid.services.motion_recorder import body_fingerprint, record_program_clip
    t0 = time.time()
    prompt = job["prompt"]
    try:
        gene = compose_robot(prompt, llm=None)
        body_id = body_fingerprint(gene)
        plan, how = _program_for(gene, search=job["search"], seed=job["seed"])
        if plan is None:
            return {"prompt": prompt, "body_id": body_id, "status": how, "clips": [], "secs": time.time() - t0}
        base = {"control_frequency_hz": 50.0, **plan}
        clips = []
        for field, factor in [(None, 1.0)] + VARIANTS:
            program = dict(base)
            note = [f"program from {how}"]
            if field:
                program[field] = float(program[field]) * factor
                note.append(f"variant: {field} x {factor}")
            meta, arrays, _ = record_program_clip(gene, program, steps=job["steps"], body_id=body_id,
                                                  body_label=prompt, notes=note)
            clips.append((meta.to_dict(), arrays))
        return {"prompt": prompt, "body_id": body_id, "status": how, "gene": gene.to_dict(), "clips": clips,
                "secs": time.time() - t0}
    except Exception as exc:  # noqa: BLE001 - one bad body must not sink the corpus; it is reported
        return {"prompt": prompt, "status": f"error: {type(exc).__name__}: {exc}"[:200], "clips": [],
                "secs": time.time() - t0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="trajectory store directory (created if missing)")
    ap.add_argument("--steps", type=int, default=3000, help="physics steps per clip (3000 = 6 s at dt 0.002)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-search", action="store_true", help="skip the CEM search for bodies with no program")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", action="append", help="compose these prompts instead of the default list")
    args = ap.parse_args(argv)

    mem = _sandbox_memory()
    print(f"flywheel memory sandboxed at {mem}", flush=True)
    sys.path.insert(0, str(ROOT / "src"))
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from virturoid.schemas.gene import RobotGene
    from virturoid.schemas.motion_tokens import MotionClipMeta
    from virturoid.services.motion_recorder import body_fingerprint
    from virturoid.services.trajectory_store import TrajectoryStore

    store = TrajectoryStore(args.root)
    jobs = [{"prompt": p, "steps": args.steps, "search": not args.no_search, "seed": args.seed}
            for p in (args.prompt or DEFAULT_PROMPTS)]
    seen: dict[str, str] = {}
    added = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_one_body, j) for j in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            bid = res.get("body_id")
            tag = f"{res['prompt']:36s} {res['status']:28s} {res['secs']:6.1f}s"
            if bid and bid in seen:
                print(f"{tag}  same body as {seen[bid]!r}, skipped", flush=True)
                continue
            if not res["clips"]:
                print(f"{tag}  no clips", flush=True)
                continue
            seen[bid] = res["prompt"]
            gene = RobotGene.from_dict(res["gene"])
            if body_fingerprint(gene) != bid:
                print(f"{tag}  gene does not round-trip to the same body, skipped", flush=True)
                continue
            store.add_body(bid, gene, label=res["prompt"])
            verdicts = []
            for meta_d, arrays in res["clips"]:
                meta = MotionClipMeta(**meta_d)
                store.add(meta, arrays)
                added += 1
                verdicts.append("C" if meta.credible else ".")
            print(f"{tag}  {len(res['clips'])} clips [{''.join(verdicts)}]", flush=True)
    metas = store.metas()
    print(f"done in {time.time() - t0:.0f}s: {added} clips added; store holds {len(metas)} clips on "
          f"{len(store.body_ids())} bodies, {sum(m.credible for m in metas)} CREDIBLE WALK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
