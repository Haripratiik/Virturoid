"""The action model on a fresh clone: the network it ships, the commands that add, the program written from words.

These run the real physics for a few seconds each. The bars are far below what was measured (action_model/results),
because MuJoCo's contacts differ a little between platforms: the test says "this still works", not "this is the score".
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "action_model"
BODY = 6164                                  # the network trained on bodies 0 to 127


@pytest.fixture(scope="module")
def am():
    """The folder's flat modules, imported without leaving them on the path of the other tests."""
    added = [str(FOLDER), str(FOLDER / "heldout" / "set_a")]
    sys.path[:0] = added
    try:
        import commands
        import eval_policy
        import gen_core
        import quad_family
        import referees
        yield {"C": commands, "E": eval_policy, "G": gen_core, "Q": quad_family, "R": referees}
    finally:
        for p in added:
            sys.path.remove(p)


def _ride(am, gait, v, knobs, yaw=0.0, seconds=4.0):
    E, C = am["E"], am["C"]
    cmd = E.make_cmd(gait, v, knobs["f"], knobs["duty"], knobs["swing"], yaw=yaw)
    r = E.rollout(C.pol(), BODY, cmd, steps=int(seconds / 0.004), frame_every=5)
    q = np.asarray(r["qpos_frames"])
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    turned = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return r, float(np.hypot(*(q[-1, :2] - q[0, :2]))), math.degrees(turned[-1] - turned[0])


def test_one_network_trots_runs_and_turns_while_running(am):
    C = am["C"]
    trot, far, _ = _ride(am, "trot", 0.30, C.TROT)
    assert trot["survived"] and trot["pattern"] == "trot" and far > 0.8
    run, ran, straight = _ride(am, "trot", 0.675, C.RUN)
    assert run["survived"] and ran > 1.5 * far and abs(straight) < 25
    both, _, turned = _ride(am, "trot", 0.675, C.RUN, yaw=0.6)      # the same 13 numbers with the turn added
    assert both["survived"] and turned > 50


def test_the_program_written_from_words_goes_under_the_bar(am):
    G, R = am["G"], am["R"]
    prog = json.loads((FOLDER / "examples" / "under_the_bar" / f"tuned_{BODY}.json").read_text(encoding="utf-8"))
    prog.pop("_search", None)
    good = sum(bool(R.REFEREES["4"](G.run(BODY, R.ROOMS["4"], prog, start=s))[0])
               for s in ((0.0, 0.0, 0.0), (0.02, -0.02, 2.0), (-0.02, 0.01, -2.0)))
    assert good >= 2


def test_a_body_is_the_same_body_every_time(am):
    Q = am["Q"]
    one, two = Q.body_xml(7), Q.body_xml(7)
    assert one == two and one != Q.body_xml(8)


def test_the_trainer_is_put_together_as_one_file(tmp_path):
    import ast
    import subprocess
    out = tmp_path / "trainer.py"
    r = subprocess.run([sys.executable, str(FOLDER / "train" / "assemble.py"), "gb", str(out), "--bodies", "2"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    names = {n.name for n in ast.walk(ast.parse(out.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef)}
    assert {"observe", "mlp"} <= names


def test_the_readme_numbers_match_the_rows():
    """Every table in action_model/README.md is a count over these rows."""
    res = FOLDER / "results"
    rows = json.loads((res / "action_network.json").read_text(encoding="utf-8"))["rows"]
    count = {}
    for r in rows:
        c = count.setdefault(r["kind"], [0, 0])
        c[0] += r["pass"]
        c[1] += 1
    assert count == {"single": [141, 156], "combined": [105, 108], "never taught": [0, 24]}
    rows = json.loads((res / "plans_from_words.json").read_text(encoding="utf-8"))["rows"]
    words = [r for r in rows if r["planner"].startswith("agent, words only")]
    assert (sum(r["pass"] for r in words), len(words), sum(r["fell"] for r in words)) == (106, 108, 0)
    hop = json.loads((res / "live_haiku_there_and_back.json").read_text(encoding="utf-8"))
    assert (hop["passes"], hop["valid"], hop["jumps"], hop["falls"], hop["hops"]) == (8, 8, 16, 0, 13)
    learned = [json.loads((res / f"heldout_{s}.json").read_text(encoding="utf-8")) for s in "abc"]
    assert learned[0]["n_learned"] == 2
