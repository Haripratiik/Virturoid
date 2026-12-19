"""A check written from words: score(m) over one try's RECORD (heldout/spec.md), run with plain builtins, math and
the helpers below only. Nothing here knows any one action; the helpers are told to the planner in its brief.

  touching(m, a, b="any")   per frame: does a touch b? a, b: "trunk", "FL", "FR", "HL", "HR", "feet" (any foot),
                            "front_feet", "hind_feet", "robot" (any part), "floor", an object's name, or "any"
  count(m, a, b)            per frame: how many of the parts named by a touch b (a: "feet", "front_feet", ...)
  held(flags)               the longest run of True, in seconds
  first(flags), last(flags) the first / last frame index where True, or None
  frac(flags)               the share of frames that are True
  at(m, t)                  the frame index nearest t seconds
  clip01(x)                 x limited to 0..1"""
import math

PARTS = ("trunk", "FL", "FR", "HL", "HR")
GROUPS = {"feet": ("FL", "FR", "HL", "HR"), "front_feet": ("FL", "FR"), "hind_feet": ("HL", "HR"),
          "robot": PARTS}
_SAFE_NAMES = ("abs", "min", "max", "len", "sum", "any", "all", "sorted", "range", "enumerate", "zip", "float",
               "int", "bool", "list", "dict", "tuple", "set", "round", "isinstance", "reversed", "map", "filter",
               "str", "ValueError", "ZeroDivisionError", "Exception", "KeyError", "IndexError", "TypeError", "None",
               "True", "False")


def _names(x):
    return set(GROUPS.get(x, (x,)))


def touching(m, a, b="any"):
    A, B = _names(a), _names(b)
    out = []
    for fr in m["contacts"]:
        hit = False
        for p, q in fr:
            if (p in A and (b == "any" or q in B)) or (q in A and (b == "any" or p in B)):
                hit = True
                break
        out.append(hit)
    return out


def count(m, a, b="any"):
    A, B = _names(a), _names(b)
    out = []
    for fr in m["contacts"]:
        on = set()
        for p, q in fr:
            if p in A and (b == "any" or q in B):
                on.add(p)
            if q in A and (b == "any" or p in B):
                on.add(q)
        out.append(len(on))
    return out


def held(flags, dt=0.02):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best * dt


def first(flags):
    for i, f in enumerate(flags):
        if f:
            return i
    return None


def last(flags):
    for i in range(len(flags) - 1, -1, -1):
        if flags[i]:
            return i
    return None


def frac(flags):
    return sum(1 for f in flags if f) / max(1, len(flags))


def at(m, t):
    ts = m["t"]
    return min(range(len(ts)), key=lambda i: abs(ts[i] - t)) if ts else 0


def clip01(x):
    return max(0.0, min(1.0, float(x)))


def _only_math(name, *args, **kw):
    if name == "math":
        return math
    raise ImportError(f"only math may be imported, not {name}")


HELPERS = {"touching": touching, "count": count, "held": held, "first": first, "last": last, "frac": frac,
           "at": at, "clip01": clip01, "math": math}


def load(src):
    """The check's score function from its source (raises on a syntax error or a missing score)."""
    import builtins
    safe = {n: getattr(builtins, n) for n in _SAFE_NAMES if hasattr(builtins, n)}
    safe["__import__"] = _only_math
    env = {"__builtins__": safe, **HELPERS}
    exec(compile(src, "check.py", "exec"), env)
    if not callable(env.get("score")):
        raise ValueError("the check must define score(m)")
    return env["score"]


def value(fn, rec):
    """(score 0..1, error text or None): a fall scores 0; a check that raises scores 0."""
    if rec.get("fell"):
        return 0.0, None
    try:
        v = float(fn(rec))
        if v != v:
            return 0.0, "the check returned NaN"
        return max(0.0, min(1.0, v)), None
    except Exception as e:  # noqa: BLE001 - any error in a check written from words scores 0, reported back
        return 0.0, f"{type(e).__name__}: {e}"
