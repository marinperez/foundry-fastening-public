"""Order in which to drive the screws of a bolt circle (no ROS, no SciPy).

Heads come from screw_heads.measure_heads: ids 1..N counter-clockwise seen from above.
Modes:
  cross : opposite heads alternate with neighbours, so the part seats evenly (4 heads: a, a+2, a+1, a+3).
  ccw / cw : plain walk around the circle.
The first head is the one nearest `start_point` (3D, same frame as Head.point) or `start_id`; else id 1.
"""
import numpy as np


def _first_index(heads, start_id=None, start_point=None):
    if start_id is not None:
        for i, h in enumerate(heads):
            if h.id == start_id:
                return i
        raise ValueError(f'no head with id {start_id}')
    if start_point is not None:
        d = [np.linalg.norm(np.asarray(h.point) - np.asarray(start_point)) for h in heads]
        return int(np.argmin(d))
    return 0


def _pattern(n, mode, direction):
    """Offsets 0..n-1 from the first head, in drive order. direction +1 = ccw, -1 = cw."""
    if mode == 'ccw':
        return [k for k in range(n)] if direction > 0 else [(-k) % n for k in range(n)]
    if mode == 'cw':
        return [(-k) % n for k in range(n)]
    if mode != 'cross':
        raise ValueError(f'unknown mode {mode!r}')
    if n % 2 == 0:
        # a, opposite, neighbour, its opposite, ...
        out = []
        for k in range(n // 2):
            out += [(direction * k) % n, (direction * k + n // 2) % n]
        return out
    # odd n: stride about n/2 visits every head once when gcd(stride, n) == 1
    stride = n // 2
    return [(direction * stride * k) % n for k in range(n)]


def order_heads(heads, mode='cross', start_id=None, start_point=None, direction=+1):
    """Heads in drive order. `heads` sorted by angle (as measure_heads returns). direction: +1 ccw, -1 cw."""
    heads = list(heads)
    n = len(heads)
    if n == 0:
        return []
    first = _first_index(heads, start_id, start_point)
    seq = [heads[(first + off) % n] for off in _pattern(n, mode, direction)]
    assert sorted(h.id for h in seq) == sorted(h.id for h in heads), 'pattern skipped a head'
    return seq


STATES = ('proud', 'seated', 'empty', 'unknown')


def drive_order(holes, states, start_point=None):
    """Which screws to drive, in order. Returns (order, skipped).

    holes:  the 4 holes from screw_tightening.perception.detect_screws_and_holes (uses .id, .kind, .point)
    states: {hole id: 'proud' | 'seated' | 'empty' | 'unknown'} from the depth check; a missing id counts as 'unknown'
    start_point: 3D bit tip position, same frame as the holes; the proud screw nearest to it goes first

    order:   only the proud screws (the same Hole objects), in cross order over all 4 holes
    skipped: {hole id: why} for the rest
    """
    holes = sorted(holes, key=lambda h: h.id)            # ids go counter-clockwise, as order_heads needs
    ids = [h.id for h in holes]
    if len(set(ids)) != len(ids):
        raise ValueError(f'duplicate hole ids: {ids}')
    for hole_id, state in states.items():
        if hole_id not in ids:
            raise ValueError(f'state given for hole {hole_id!r}, but the holes are {ids}')
        if state not in STATES:
            raise ValueError(f'hole {hole_id}: unknown state {state!r}, expected one of {STATES}')

    proud, skipped = [], {}
    for h in holes:
        state = states.get(h.id, 'unknown')
        if h.kind == 'hole':                             # the camera saw no screw here: never drive it
            skipped[h.id] = 'empty' if state in ('empty', 'unknown') else f'camera sees no screw, depth check says {state}'
        elif state == 'proud':
            proud.append(h)
        elif state == 'empty':                           # the camera saw a screw here: worth a look
            skipped[h.id] = 'depth check says empty, camera sees a screw'
        else:
            skipped[h.id] = state
    if not proud:
        return [], skipped

    first = proud[_first_index(proud, start_point=start_point)]
    wanted = {h.id for h in proud}
    # order all 4 holes, THEN drop the skipped ones, so that opposite screws still follow each other
    return [h for h in order_heads(holes, 'cross', start_id=first.id) if h.id in wanted], skipped
