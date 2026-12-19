def score(m):
    # A fall is a failed try.
    if m.get("fell"):
        return 0.0
    xs = m["trunk"]["x"]
    tops = m["trunk"]["top"]
    n = len(xs)
    if n == 0:
        return 0.0

    # Bar position and underside, from the room record (fallback: the task room).
    bar = m.get("objects", {}).get("bar")
    if bar:
        bx = bar["x"][0]
        bz = bar["z"][0]
    else:
        bx, bz = 0.8, 0.25
    underside = bz - 0.05          # bar bottom, about 0.20
    standing_top = 0.335           # trunk top when standing
    half = 0.17                    # half the trunk length (longest body)

    # Frames where the trunk is horizontally under the bar's span.
    x_first = bx - 0.05 - half
    x_last = bx + 0.05 + half
    overlap = [i for i in range(n) if x_first < xs[i] < x_last]

    # 1. Reach: how far toward the bar and through it the trunk got (partial credit).
    reach = clip01((max(xs) - (bx - 0.6)) / 0.6)

    # 2. Under: while passing, how far the trunk top sits below standing height,
    #    scaled so that a top at the bar's underside scores 1.
    if overlap:
        low_top = underside - 0.01
        under = 0.0
        for i in overlap:
            under += clip01((standing_top - tops[i]) / (standing_top - low_top))
        under = under / len(overlap)
    else:
        under = 0.0

    # 3. Clean: no part of the robot touches the bar while passing.
    if overlap:
        flags = touching(m, "robot", "bar")
        bumped = 0
        for i in overlap:
            if flags[i]:
                bumped += 1
        clean = 1.0 - bumped / len(overlap)
    else:
        clean = 0.0

    # 4. Out: the trunk ends clear on the far side of the bar.
    out = clip01((xs[-1] - (x_last + 0.05)) / 0.3)

    return clip01(0.25 * reach + 0.25 * under + 0.2 * clean + 0.3 * out)
