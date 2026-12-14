"""Where are the screws now? The part is not clamped and may turn or slide while a screw is driven (no ROS).

    follow(known, rises, rays, top, target, anchor) -> (new points {id: point}, Motion, text, ids seen again)

known: {id: head-top point} from the last look; rises: {id: its height above the face}; rays: the heads seen now,
each a line of sight (camera centre, point on it). The heads look alike, so the new look is fitted as ONE rigid motion
of the whole pattern (turn about the face normal + shift):
  * every hypothesis "known screw i is seen head j, turned by theta" (theta on a 2 deg grid within MAX_TURN), refined
    by a least-squares fit on the screws it explains; a seen head explains a screw if it is within FOLLOW_TOL. Each
    line of sight is cut at the height of the screw it is compared with, so a screw standing up is not misplaced;
  * kept: turn <= MAX_TURN, middle of the screws shifted <= MAX_SHIFT, at least half of the screws found again
    (and at least 2, unless there is only one);
  * best = most screws explained, then the least motion. If another such hypothesis puts the target screw more than
    config.MAX_SCREW_SHIFT (3 mm) elsewhere, it cannot tell which screw is which: TryAgain. The screw driven last
    (`anchor`; the part tends to pivot about it) may settle that, as in screw_cell.
Screws seen again get their measured position, the others where the motion puts them.
"""
import math
from dataclasses import dataclass

import numpy as np

from screw_tightening import config
from screw_tightening.errors import TryAgain
from tighten_anything import settings


@dataclass
class Motion:
    """Rigid motion in the face plane: xy -> R(turn) (xy - pivot) + pivot + shift."""
    turn: float
    pivot: np.ndarray
    shift: np.ndarray

    def apply(self, xy):
        c, s = math.cos(self.turn), math.sin(self.turn)
        xy = np.atleast_2d(xy) - self.pivot
        return xy @ np.array([[c, s], [-s, c]]) + self.pivot + self.shift


def kabsch_2d(a, b):
    """Best turn + shift taking points a onto b (same order). Returns Motion (pivot = centroid of a)."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    turn = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]) if len(a) > 1 else 0.0
    return Motion(turn, ca, cb - ca)


def _assign(pred, cuts, tol):
    """Greedy one-to-one: known screw i <-> seen head j, distance between pred[i] and cuts[j, i] under tol.
    Returns {i: j}."""
    dist = np.linalg.norm(cuts - pred[None, :, :], axis=2)          # (seen, known)
    pairs = sorted((dist[j, i], i, j) for j, i in zip(*np.nonzero(dist < tol)))
    out, used = {}, set()
    for _, i, j in pairs:
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def follow(known, rises, rays, top, target, anchor=None):
    """See the module docstring. rays: list of (camera centre (3,), point on the line (3,)), base_link."""
    ids = sorted(known)
    n_known = len(ids)
    need = 1 if n_known == 1 else max(2, math.ceil(0.5 * n_known))
    if len(rays) < need:
        raise TryAgain(f"only {len(rays)} screw head(s) seen; at least {need} of the {n_known} are needed to know "
                       "where the part is now")
    k_xy = top.to_plane(np.array([known[i] for i in ids]))               # (N, 2)
    n, d = top.normal, top.d
    # cuts[j, i]: line of sight j cut at the height of known screw i, in plane coordinates
    cuts = np.zeros((len(rays), n_known, 2))
    for j, (cam, point) in enumerate(rays):
        cam, direction = np.asarray(cam, float), np.asarray(point, float) - np.asarray(cam, float)
        for col, i in enumerate(ids):
            s = (rises[i] - (n @ cam + d)) / (n @ direction)
            cuts[j, col] = top.to_plane(cam + s * direction)[0]
    centroid = k_xy.mean(axis=0)
    step = math.radians(2.0)            # 1 deg off at 70 mm from the middle = 1.2 mm: well within FOLLOW_TOL
    turns = [0.0] if n_known == 1 else np.arange(-settings.MAX_TURN, settings.MAX_TURN + 1e-9, step)

    hypotheses, seen_keys = [], set()
    for theta in turns:
        c, s = math.cos(theta), math.sin(theta)
        rot = (k_xy - centroid) @ np.array([[c, s], [-s, c]]) + centroid
        for i in range(n_known):
            for j in range(len(rays)):
                pred = rot + (cuts[j, i] - rot[i])
                pairs = _assign(pred, cuts, settings.FOLLOW_TOL)
                if len(pairs) < need:
                    continue
                for _ in range(2):                                       # refine on the screws it explains
                    motion = kabsch_2d(k_xy[list(pairs)], np.array([cuts[jj, ii] for ii, jj in pairs.items()]))
                    pred = motion.apply(k_xy)
                    pairs = _assign(pred, cuts, settings.FOLLOW_TOL)
                    if len(pairs) < need:
                        break
                if len(pairs) < need:
                    continue
                key = tuple(sorted(pairs.items()))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                moved = float(np.linalg.norm(motion.apply(centroid)[0] - centroid))
                hypotheses.append(dict(pairs=pairs, motion=motion, pred=pred, moved=moved,
                                       cost=abs(motion.turn) / settings.MAX_TURN + moved / settings.MAX_SHIFT))
    ok = [h for h in hypotheses if abs(h["motion"].turn) <= settings.MAX_TURN and h["moved"] <= settings.MAX_SHIFT]
    if not ok:
        raise TryAgain(f"the {len(rays)} head(s) seen do not fit the {n_known} known screw(s) after a turn of at most "
                       f"{math.degrees(settings.MAX_TURN):.0f} deg and a shift of at most "
                       f"{settings.MAX_SHIFT * 1000:.0f} mm (did the part move more, or fall over?)")
    most = max(len(h["pairs"]) for h in ok)
    best_set = sorted([h for h in ok if len(h["pairs"]) == most], key=lambda h: h["cost"])
    col = ids.index(target)

    def target_at(h):
        return h["pred"][col]

    best = best_set[0]
    others = [h for h in best_set[1:] if np.linalg.norm(target_at(h) - target_at(best)) > config.MAX_SCREW_SHIFT]
    note = ""
    if others:
        if anchor in known:                  # the part pivots about the screw just driven: it barely moves
            a = ids.index(anchor)
            still = [h for h in best_set if np.linalg.norm(h["pred"][a] - k_xy[a]) < config.MAX_ANCHOR_MOVE]
            if still and all(np.linalg.norm(target_at(h) - target_at(still[0])) <= config.MAX_SCREW_SHIFT
                             for h in still):
                best, note = still[0], f" (told apart by screw {anchor}, the one driven last)"
            else:
                raise TryAgain(f"the screws fit the last look in {len(others) + 1} ways that put screw {target} "
                               "in different places: cannot tell which screw is which")
        else:
            raise TryAgain(f"the screws fit the last look in {len(others) + 1} ways that put screw {target} in "
                           "different places: cannot tell which screw is which")

    motion, pairs = best["motion"], best["pairs"]
    new = {}
    for col_i, i in enumerate(ids):
        xy = cuts[pairs[col_i], col_i] if col_i in pairs else best["pred"][col_i]
        new[i] = top.from_plane(xy[None, :], rises[i])[0]
    text = (f"part turned {math.degrees(motion.turn):+.1f} deg, screws' middle moved {best['moved'] * 1000:.1f} mm; "
            f"{len(pairs)}/{n_known} screws seen again" + note)
    return new, motion, text, [i for col_i, i in enumerate(ids) if col_i in pairs]
