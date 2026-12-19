#!/usr/bin/env python
"""Split the test suite into parts that take about as long, so CI can run them on several machines at once.

    python -m pytest -q --part 2/5                     the second of five parts (the option is in tests/conftest.py)
    python scripts/suite_parts.py suite-part-*.xml     record the times again, from the reports of a CI run

A test file is never cut in two. The longest goes first, each to the part that has the least to do so far, by the
seconds in ``suite_seconds.json``. Those seconds only decide how even the parts are: a file that is not in the table
runs too, in exactly one part.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "suite_seconds.json"
QUICK_S = 3.0       # a file faster than this is left out of the table, and a file not in the table counts as this


def part(text: str) -> tuple[int, int]:
    """``"2/5"`` as ``(2, 5)``."""
    n, of = (int(x) for x in text.split("/"))
    if not 1 <= n <= of:
        raise ValueError(f"there is no part {n} of {of}")
    return n, of


def split(files, of: int, seconds: dict | None = None) -> list[list[str]]:
    """``files`` in ``of`` lists, each file in exactly one of them."""
    seconds = json.loads(TABLE.read_text(encoding="utf-8")) if seconds is None else seconds
    parts: list[list[str]] = [[] for _ in range(of)]
    work = [0.0] * of
    for f in sorted(set(files), key=lambda f: (-seconds.get(f, QUICK_S), f)):
        least = work.index(min(work))
        parts[least].append(f)
        work[least] += seconds.get(f, QUICK_S)
    return parts


def read_times(reports) -> dict:
    """Seconds per test file in pytest's junit reports."""
    seconds: dict = {}
    for report in reports:
        for case in ET.parse(report).getroot().iter("testcase"):
            stem = next((s for s in case.get("classname", "").split(".") if s.startswith("test_")), None)
            if stem:
                f = f"tests/{stem}.py"
                seconds[f] = seconds.get(f, 0.0) + float(case.get("time") or 0)
    return seconds


def main(reports) -> int:
    if not reports:
        print(__doc__)
        return 2
    times = read_times(reports)
    slow = {f: round(s) for f, s in sorted(times.items()) if s >= QUICK_S}
    TABLE.write_text(json.dumps(slow, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(times)} files, {sum(times.values()) / 60:.0f} min in all, {len(slow)} of them in {TABLE.name}")
    for n, files in enumerate(split(times, 5), 1):
        print(f"  part {n} of 5: {len(files)} files, {sum(times[f] for f in files) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
