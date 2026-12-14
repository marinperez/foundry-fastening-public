"""Self-test for screw_perception.view_poses (no ROS, no robot)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from screw_perception.view_poses import BASELINE, HEIGHT, camera_to_tip, view_positions  # noqa: E402

# camera of the tested views: looking down, image-right = (-0.997, 0.072, 0.002), image-down = (0.072, 0.997, ...)
RIGHT = np.array([-0.997, 0.072, 0.002])
R = np.column_stack((RIGHT, np.cross([0, 0, -1.0], RIGHT), [0.0, 0.027, -1.0]))


def test_two_views():
    a, b = view_positions([-0.127, -0.423, 0.058], R)
    assert abs(np.linalg.norm(a - b) - BASELINE) < 1e-9
    assert abs(a[2] - 0.058 - HEIGHT) < 1e-9 and abs(b[2] - a[2]) < 1e-9
    assert (a - b) @ RIGHT > 0                      # A on the +image-x side
    assert abs((a - b) @ [0, 0, 1]) < 1e-9


def test_inside_the_tested_offsets():
    """The two tested part positions: the working cameras were 129-209 mm (A) and 148-233 mm (B) from the centre
    along image-x; the symmetric placement (181.5 mm) is inside both ranges."""
    centre = np.array([-0.085, -0.424, 0.058])
    a, b = view_positions(centre, R)
    assert 0.129 <= (a - centre) @ RIGHT <= 0.209 and 0.148 <= (centre - b) @ RIGHT <= 0.233


def test_third_view_and_errors():
    views = view_positions([0, 0, 0], R, third=True)
    assert len(views) == 3
    lift = np.array([0, 0, HEIGHT])
    assert abs((views[2] - lift) @ RIGHT) < 1e-9                       # on the perpendicular axis
    assert abs(np.linalg.norm(views[2] - lift) - BASELINE / 2) < 1e-9  # same distance from the centre as A and B
    try:
        view_positions([0, 0, 0], np.eye(3))        # camera looking along +z of the world: not "down"
        assert False
    except ValueError:
        pass


def test_camera_to_tip():
    tip = camera_to_tip([0.1, 0.2, 0.3], np.diag([1.0, -1.0, -1.0]), [-0.05, -0.048, -0.119])
    assert np.allclose(tip, [0.15, 0.152, 0.181])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
