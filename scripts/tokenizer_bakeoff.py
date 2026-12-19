"""Run the Phase 1 tokenizer bake-off on a trajectory store and write a JSON + Markdown report.

Usage::

    python scripts/tokenizer_bakeoff.py --root build/trajectories/crawl_v1 --out reports/tokenizer_bakeoff/crawl_v1

Replays every decoded clip in physics, so it needs MuJoCo. ``--no-replay`` scores reconstruction only.
The flywheel bank is never written (VIRTUROID_MEMORY_DIR is sandboxed the same way build_motion_corpus does).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="trajectory store directory")
    ap.add_argument("--out", required=True, help="report path without extension")
    ap.add_argument("--folds", type=int, default=4, help="k-fold by body; every body held out once")
    ap.add_argument("--jitter-rad", type=float, default=1e-4, help="noise for the verdict-flip floor row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-replay", action="store_true")
    args = ap.parse_args(argv)

    if Path(os.environ.get("VIRTUROID_MEMORY_DIR") or "_unset_").resolve() == (ROOT / "build" / "memory").resolve():
        sys.exit("refusing to run with VIRTUROID_MEMORY_DIR pointed at the real bank (build/memory)")
    os.environ.setdefault("VIRTUROID_MEMORY_DIR", tempfile.mkdtemp(prefix="virturoid_bakeoff_memory_"))
    sys.path.insert(0, str(ROOT / "src"))
    from virturoid.services.tokenizer_bakeoff import report_markdown, run_bakeoff
    from virturoid.services.trajectory_store import TrajectoryStore

    report = run_bakeoff(TrajectoryStore(args.root), folds=args.folds, seed=args.seed,
                         replay=not args.no_replay, jitter_rad=args.jitter_rad)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    md = report_markdown(report, title=f"Tokenizer bake-off: {Path(args.root).name}")
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
