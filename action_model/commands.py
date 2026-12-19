"""The command table: the named gaits as points in the network's command space, and the loader for a trained network.

A command is (speed v, step rate f, duty, swing height, four footfall offsets, four leg-mask numbers, yaw rate).
Speed is dimensionless: v = m/s / sqrt(g * standing height), so one command means the same gait on every body.
eval_policy.make_cmd builds the 13 numbers from a gait's name and the knobs below."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "nets", "z.npz")           # the locked action network (README.md says how it was made)
SEEDS = ([int(x) for x in os.environ["D_SEEDS"].split(",")] if os.environ.get("D_SEEDS")
         else list(range(6000, 6012)))              # the 12 test bodies; training used bodies 0 to 127

TROT = dict(f=2.2, duty=0.65, swing=0.15)
WALK = dict(f=1.8, duty=0.75, swing=0.15)
RUN = dict(f=3.25, duty=0.425, swing=0.175)
BOUND = dict(f=2.75, duty=0.375, swing=0.175)
JUMP = dict(f=2.4, duty=0.375, swing=0.175)
LIFT = dict(f=1.5, duty=0.55, swing=0.2)

_P = {}


def pol(path=NET):
    """The network at ``path`` (cached). A relative path is read from this folder."""
    from eval_policy import load_policy
    if path not in _P:
        _P[path] = load_policy(path if os.path.isabs(path) else os.path.join(HERE, path))
    return _P[path]


def _init():
    """Worker start-up: run below normal priority, so a long evaluation leaves the machine usable."""
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass
