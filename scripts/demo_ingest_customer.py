"""Bring your own robot, end to end: drop a folder in, run its own controller, improve it, change the design, improve again.

    python scripts/demo_ingest_customer.py

The folder holds what a customer would have: a robot model, a bill of materials, a CAD mesh, a controller with its
parameters, and a few sentences. The robot in it is a quadruped this repo exported earlier (build/agent_exports/...).
A fresh clone has none, so the first run builds and exports one, which takes a few minutes. Later runs reuse it.

Steps: (1) assemble the folder, (2) ingest it into one editable robot, (3) run the customer's controller in physics and
tune it, (4) give the robot a 2 kg payload, (5) run the old controller on the new body and tune it again. Every number
is measured in this run.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("VIRTUROID_NO_LOCAL_ENV", "1")

PAYLOAD_KG = 2.0


def _find_quad_export() -> Path | None:
    """A quadruped exported earlier (its model, parts, controller and parameters) to stand in for the customer's."""
    for d in sorted((ROOT / "build" / "agent_exports").glob("robot_*")):
        needed = [d / "robot.xml", d / "bom.json", d / "software" / "gait_controller.py",
                  d / "software" / "controller" / "policy_params.json"]
        if all(p.exists() for p in needed):
            try:
                if json.loads((d / "bom.json").read_text(encoding="utf-8")).get("robot_class") == "quadruped":
                    return d
            except Exception:  # noqa: BLE001
                continue
    return None


def _build_quad_export() -> Path | None:
    """No exported quadruped on this machine yet: build one offline and export it, as any user would."""
    from virturoid.services.agent_tools import call_tool
    print("   no exported quadruped on this machine yet, so building one first (a few minutes, once) ...", flush=True)
    rid = call_tool("create_robot", {"prompt": "a quadruped robot dog"}).get("result", {}).get("robot_id")
    if rid:
        call_tool("export_held", {"robot_id": rid})
    return _find_quad_export()


def assemble_customer_folder(dst: Path) -> Path | None:
    """The folder a customer would hand over, put together from that export."""
    exp = _find_quad_export() or _build_quad_export()
    if exp is None:
        return None
    proj = dst / "customer_robot"
    for sub in ("control", "cad"):
        (proj / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(exp / "robot.xml", proj / "dog.xml")
    shutil.copy(exp / "bom.json", proj / "bom.json")
    shutil.copy(exp / "software" / "gait_controller.py", proj / "control" / "gait_controller.py")
    shutil.copy(exp / "software" / "controller" / "policy_params.json", proj / "control" / "policy_params.json")
    stl = next((exp / "cad").rglob("*.stl"), None)
    if stl is not None:
        shutil.copy(stl, proj / "cad" / stl.name)
    (proj / "README.txt").write_text(
        "Our quadruped 'Lynx'. We want to simulate it, improve our gait controller (control/gait_controller.py), and "
        "then see how it does with more weight on its back.", encoding="utf-8")
    return proj


def _walk(m: dict | None) -> str:
    m = m or {}
    return f"{m.get('forward_m')} m, {'a credible walk' if m.get('credible') else 'not a credible walk'}"


def _tune(call_tool, rid: str, script: str) -> dict:
    """Run their controller on the robot as it stands, then search for a better one from there."""
    return call_tool("adopt_control_script", {"robot_id": rid, "script_path": script,
                                              "generations": 6, "pop": 16, "steps": 800}).get("result", {})


def main() -> int:
    from virturoid.services.agent_tools import call_tool

    work = Path(tempfile.mkdtemp(prefix="virturoid_customer_"))
    os.environ.setdefault("VIRTUROID_SESSION_DIR", str(work / "session"))

    print("1) The customer's folder")
    proj = assemble_customer_folder(work)
    if proj is None:
        print("   could not build a quadruped to stand in for the customer's robot; see the messages above.")
        return 1
    for p in sorted(q for q in proj.rglob("*") if q.is_file()):
        print(f"   {p.relative_to(proj).as_posix()}")

    print("\n2) Ingest it into one editable robot")
    ing = call_tool("ingest_project", {"project_path": str(proj),
                                       "description": (proj / "README.txt").read_text(encoding="utf-8")})
    ing = ing.get("result", {})
    rid, scripts = ing.get("robot_id"), ing.get("control_scripts", [])
    if not rid:
        print("   no robot came out of it:", ing.get("warnings"))
        return 1
    print(f"   {rid}: a {ing.get('import', {}).get('robot_class')}")
    print(f"   controllers found: {[os.path.basename(c) for c in scripts]}")
    script = next((c for c in scripts if c.endswith(".py")), None)
    if script is None:
        print("   no controller was found in the folder, so there is nothing to run.")
        return 1

    print("\n3) Run their controller in physics, then tune it")
    first = _tune(call_tool, rid, script)
    if first.get("error"):
        print(f"   {first['error']}")
        return 1
    print(f"   theirs: {_walk(first.get('utilised'))}\n   tuned:  {_walk(first.get('improved'))}")
    print(f"   verdict on the tuned robot: "
          f"{call_tool('verify_robot', {'robot_id': rid, 'mode': 'quick'}).get('result', {}).get('verdict')}")

    print(f"\n4) Change the design: {PAYLOAD_KG:g} kg on its back")
    edit = call_tool("edit_robot", {"robot_id": rid, "ops": [{"op": "set_payload", "args": {"payload_kg": PAYLOAD_KG}}]})
    before, after = ((edit.get("result", {}).get("diffs") or [{}])[0].get("total_mass_kg") or [None, None])[:2]
    print(f"   the robot went from {before} to {after} kg")

    print("\n5) The same controller on the heavier robot, then tuned for it")
    second = _tune(call_tool, rid, script)
    print(f"   theirs: {_walk(second.get('utilised'))}\n   tuned:  {_walk(second.get('improved'))}")
    print(f"   verdict on the tuned robot: "
          f"{call_tool('verify_robot', {'robot_id': rid, 'mode': 'quick'}).get('result', {}).get('verdict')}")
    print(f"\nEvery number above was measured in physics in this run. Session files: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
