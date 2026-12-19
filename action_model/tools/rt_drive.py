"""The live runtime with no LLM: start the runtime, send scripted sub-goals, print pages.
{door} / {box:orange} in a sub-goal is replaced by the id of the first remembered object of that kind;
{why:trench} by the first #N trench that the "why you are asked now" part of the last page that had one names
(a fresh 'page' or an idle 'wait' has no such part), else by the first remembered trench.
WAIT waits until all sub-goals are done, an issue, or the episode's end (not at a check-in, a 'found', or one
sub-goal of several done).
usage: python tools/rt_drive.py EPDIR TASK BODY DET SPEED "goal1" "goal2" ..."""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def cli(ep, *args):
    r = subprocess.run([PY, os.path.join(HERE, "rt_cli.py"), ep, *args], capture_output=True, text=True, timeout=900)
    return r.stdout + r.stderr


def fill(goal, page, asked=""):
    def rep(m):
        kind = m.group(1)
        colour = m.group(2)
        if kind == "why":                       # {why:trench}: the first #N trench the last issue names
            if "why you are asked now" in asked:
                part = asked.split("why you are asked now", 1)[1].split("\nyou:", 1)[0]
                mm = re.search(r"#(\d+) " + re.escape(colour or ""), part)
                if mm:
                    return "#" + mm.group(1)
            kind, colour = colour, None
        for line in page.splitlines():
            mm = re.match(r"\s+#(\d+) (.+?):", line)
            if mm and kind in mm.group(2) and (colour is None or colour in mm.group(2)):
                return "#" + mm.group(1)
        return "#0"
    return re.sub(r"\{(\w+)(?::(\w+))?\}", rep, goal)


def main():
    ep, task, body, det, speed = sys.argv[1:6]
    goals = sys.argv[6:]
    os.makedirs(ep, exist_ok=True)
    open(os.path.join(ep, "planner.txt"), "w").write("script: tools/rt_drive.py, a fixed plan, no LLM\n")
    log = open(os.path.join(ep, "server.log"), "w")
    srv = subprocess.Popen([PY, os.path.join(HERE, "rt_server.py"), ep, task, body, "--det", det, "--speed", speed,
                            "--max-s", os.environ.get("RT_MAX_S", "400"),
                            "--noise-seed", os.environ.get("RT_NOISE_SEED", "0")],   # noiseseed: per episode
                           stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if os.path.exists(os.path.join(ep, "port")):
            break
        time.sleep(0.5)
    page = cli(ep, "start")
    print("=== start\n" + page, flush=True)
    think = float(os.environ.get("THINK", "0"))          # seconds an LLM would think before each answer
    asked = page
    for g in goals:
        time.sleep(think)
        if g == "WAIT":                                   # wait for the sub-goals already running
            for _ in range(400):                          # until all sub-goals are done, an issue, or the end
                page = cli(ep, "wait")
                print("=== wait\n" + page, flush=True)
                if "why you are asked now" not in page or "episode is over" in page:
                    break
                why = page.split("why you are asked now", 1)[1].split("\nyou:", 1)[0]
                if "all_done:" in why or "issue:" in why:
                    break
            asked = page if "why you are asked now" in page else asked
            continue
        g2 = fill(g, page if "{" not in g else cli(ep, "page"), asked)
        page = cli(ep, "go", g2)
        asked = page if "why you are asked now" in page else asked
        print(f"=== go {g2}\n" + page, flush=True)
        if "episode is over" in page:
            break
    print(cli(ep, "done"))
    srv.wait(timeout=60)


if __name__ == "__main__":
    main()
