"""Is every screw all the way in?  Parallax from two views of the finished part (no ROS, NumPy only).

The arm photographs the part from view A, slides sideways and photographs it from view B. The top of each
screw head is found in both pictures (its circle centre), the two lines of sight are intersected, and that
gives the head-top height. A seated head sits at the same height as the other seated heads; a head that is
not all the way in sits higher.

    judge({1: P1, 2: P2, 3: None, 4: P4})   ->   {1: 'seated', 2: 'proud', 3: 'empty', 4: 'seated'}

States are the ones screw_order.drive_order expects: 'seated', 'proud', 'empty', 'unknown'.

LIMIT: the reference is the two LOWEST heads, so it assumes at least two screws are seated. With three or four
raised screws that assumption is false and a raised screw can be called seated. `depth_proud` (optional) is a
weak safety net against that; the real fix needs a height reference that does not depend on the screws.
"""
import numpy as np

PROUD_TOL = 0.0009      # m: a head more than this above the reference is "proud" (tested 5 states, 2 mm and 1 mm rises)
REF_TOL = 0.0008        # m: the two lowest heads must agree this well, else the reference is not trusted
DEPTH_NET = 0.0010      # m: depth check height that counts as "raised" for the safety net
ABS_TOL = 0.0025        # m: with a fixed seated height, a head more than this above it is "proud"
ABS_WARN = 0.0015       # m: ...and if 3 or more heads are this high, the two-lowest reference cannot be trusted
UP = np.array([0.0, 0.0, 1.0])


def triangulate(origin_a, dir_a, origin_b, dir_b):
    """Closest point between two lines of sight. Returns (midpoint, distance between the lines)."""
    A = np.column_stack((dir_a, -np.asarray(dir_b)))
    s = np.linalg.lstsq(A, np.asarray(origin_b) - np.asarray(origin_a), rcond=None)[0]
    pa = np.asarray(origin_a) + s[0] * np.asarray(dir_a)
    pb = np.asarray(origin_b) + s[1] * np.asarray(dir_b)
    return (pa + pb) / 2, float(np.linalg.norm(pa - pb))


def judge(tops, up=UP, depth_proud=None, proud_tol=PROUD_TOL, ref_tol=REF_TOL, seated_z=None,
          abs_tol=ABS_TOL, abs_warn=ABS_WARN):
    """tops: {hole id: head-top point (3,) | None (empty hole) | 'unknown' (the views disagree)}.

    depth_proud: optional {id: height m from the depth camera}.
    seated_z: optional fixed height (m, along `up`, same frame as the points) of a SEATED head top, measured once
        from photos of a seated part with these same A/B positions. It is NOT the part's height above the table:
        the table cannot be measured that precisely. It is only as good as the part sitting where it sat then
        (moving it a few cm shifted every head by ~1.5 mm). Heads over seated_z + abs_tol are proud whatever the
        other screws do; if 3 or more are over seated_z + abs_warn, everything is 'unknown'.
    Returns (states {id: state}, info {...}).
    """
    up = np.asarray(up, float) / np.linalg.norm(up)
    states, notes, rise = {}, [], {}
    present = {i: float(np.dot(p, up)) for i, p in tops.items() if isinstance(p, np.ndarray)}
    for i, p in tops.items():
        if p is None:
            states[i] = 'empty'
        elif isinstance(p, str):
            states[i] = 'unknown'
            notes.append(f'hole {i}: the two views disagree about it')
    todo = [i for i in present]
    if len(todo) < 3:
        for i in todo:
            states[i] = 'unknown'
        notes.append(f'only {len(todo)} screw(s) seen: at least 3 are needed to judge (two seated ones are the reference)')
        return states, dict(rise_mm={}, notes=notes)

    order = sorted(todo, key=lambda i: present[i])
    low2 = order[:2]
    if present[low2[1]] - present[low2[0]] > ref_tol:
        for i in todo:
            states[i] = 'unknown'
        notes.append(f'the two lowest heads differ by {(present[low2[1]] - present[low2[0]]) * 1000:.2f} mm '
                     f'(limit {ref_tol * 1000:.1f}): no trustworthy reference')
        return states, dict(rise_mm={}, notes=notes)
    ref = (present[low2[0]] + present[low2[1]]) / 2

    if depth_proud:
        raised = [i for i in todo if depth_proud.get(i, 0.0) > DEPTH_NET]
        if len(raised) >= 3:
            for i in todo:
                states[i] = 'unknown'
            notes.append(f'the depth camera sees {len(raised)} screws standing up: the "two seated screws" '
                         'reference cannot be trusted')
            return states, dict(rise_mm={}, notes=notes)

    for i in todo:
        rise[i] = (present[i] - ref) * 1000
        states[i] = 'proud' if present[i] - ref > proud_tol else 'seated'
    notes.append(f'reference = the two lowest heads (holes {low2[0]}, {low2[1]}); assumes at least two screws are seated')
    if seated_z is not None:
        high = {i: present[i] - seated_z for i in todo}
        notes.append(f'fixed reference: a seated head is at {seated_z * 1000:.1f} mm; heads over +{abs_tol * 1000:.1f} mm are '
                     'proud (valid only if the part sits where it did when this was measured)')
        if sum(h > abs_warn for h in high.values()) >= 3:
            for i in todo:
                states[i] = 'unknown'
            notes.append('3 or more heads are high against the fixed reference: the two-lowest reference cannot be trusted')
        else:
            for i in todo:
                if high[i] > abs_tol and states[i] == 'seated':
                    states[i] = 'proud'
                    notes.append(f'hole {i}: {high[i] * 1000:+.1f} mm against the fixed reference')
            rise.update({i: max(rise[i], high[i] * 1000) for i in todo})
    return dict(sorted(states.items())), dict(rise_mm=rise, notes=notes)


def summary(states):
    """One line for people: which screws are in and which need checking."""
    good = [i for i, s in sorted(states.items()) if s == 'seated']
    bad = [(i, s) for i, s in sorted(states.items()) if s in ('proud', 'unknown')]
    empty = [i for i, s in sorted(states.items()) if s == 'empty']
    text = f"{len(good)} of {len(states) - len(empty)} screws seated"
    if bad:
        text += '; CHECK ' + ', '.join(f"screw {i} ({'not all the way in' if s == 'proud' else 'could not be judged'})" for i, s in bad)
    if empty:
        text += '; empty hole(s): ' + ', '.join(map(str, empty))
    return text
