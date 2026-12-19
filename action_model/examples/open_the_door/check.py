def score(m):
    # Task: "Open the door and go through."
    # Round 1 runs showed the door swinging open (74-83 deg) and then springing
    # back to about 6 deg after the robot had passed, while the old check took the
    # global maximum. The words ask for the door to be open WHILE the robot passes,
    # so the opening is measured in the frames where the trunk is at the door plane.
    # A brush against the frame posts costs a little.
    if m.get("fell"):
        return 0.0
    xs = m["trunk"]["x"]
    if not xs:
        return 0.0
    door = m["objects"].get("door")
    qs = door.get("q", []) if door else []
    maxx = max(xs)
    end_x = xs[-1]
    # approach: partial credit up to just past the door
    reach = clip01(maxx / 1.42)
    # door open while the trunk is at the door plane (x from 0.9 to 1.3 m)
    window = [i for i, x in enumerate(xs) if 0.9 <= x <= 1.3 and i < len(qs)]
    open_during = max([qs[i] for i in window]) if window else 0.0
    opened = clip01(open_during / 40.0)
    # through: trunk rear edge (0.17 m behind the centre) past the frame back edge at 1.25 m
    through = clip01((end_x - 0.17 - 1.25) / 0.15)
    # brushing a frame post while passing costs 0.1
    brush = 0.0
    if any(touching(m, "trunk", "frame_left")) or any(touching(m, "trunk", "frame_right")):
        brush = 0.1
    return clip01(0.25 * reach + 0.35 * opened + 0.4 * through - brush)
