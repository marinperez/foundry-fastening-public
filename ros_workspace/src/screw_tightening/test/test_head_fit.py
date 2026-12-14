"""head_fit: synthetic lines of sight from a camera going down (as in screw_cell), no ROS.
Run: /usr/bin/python3 test/test_head_fit.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from screw_tightening.head_fit import fit_head

OFF = np.array([0.0515, 0.0467, 0.1197])           # camera - tip, base_link (live TF 11 Dec)


def sightings(head, plane_z, tips_z, noise, rng, n=np.array([0, 0, 1.0]), outliers=0):
    cams, meas = [], []
    for z in tips_z:
        c = np.array([head[0], head[1], z]) + OFF
        d = head - c
        t = (plane_z - c[2]) / d[2]
        m = c + t * d
        m[:2] += rng.normal(0, noise, 2)
        cams.append(c); meas.append(m)
    for k in range(outliers):
        meas[3 * k + 1][:2] += 0.002
    return np.array(cams), np.array(meas)


def test():
    rng = np.random.default_rng(1)
    head = np.array([0.45, -0.07, 0.062])
    for err, heights, noise in ((0.004, np.linspace(0.10, 0.02, 60), 5e-5), (-0.003, np.linspace(0.10, 0.02, 60), 5e-5),
                                (0.004, np.linspace(0.02, 0.004, 90), 7e-5), (0.0, np.linspace(0.1, 0.02, 40), 5e-5)):
        cams, meas = sightings(head, head[2] + err, head[2] + heights, noise, rng, outliers=3)
        f = fit_head(cams, meas, np.array([0.44, -0.06, head[2] + err]), np.array([0, 0, 1.0]))
        side = np.linalg.norm(f.point[:2] - head[:2])
        print(f"assumed plane {err * 1000:+.1f} mm, tip {heights[0] * 1000:.0f}->{heights[-1] * 1000:.0f} mm: "
              f"offset {f.offset * 1000:+.2f} +- {f.sigma * 1000:.2f} mm, sideways miss {side * 1000:.3f} mm, used {f.used}")
        assert abs(f.offset + err) < 4 * f.sigma + 1e-4, f
        assert side < 0.15e-3, side
        naive = np.linalg.norm(meas[-1][:2] - head[:2])   # what the tracker alone would aim at, at the lowest point
        print(f"   tracker alone at the lowest point is {naive * 1000:.2f} mm off")
    assert fit_head(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.array([0, 0, 1.0])) is None
    print("head fit ok")


if __name__ == "__main__":
    test()
