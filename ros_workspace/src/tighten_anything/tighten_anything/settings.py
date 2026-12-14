"""Numbers used only by screw_anything. Distances in m.

Everything about moving onto a screw and driving it (heights, speeds, tries, the live tracker) is NOT here: it is
screw_tightening.config, shared with screw_cell, because screw_anything uses screw_cell's code for that part unchanged.
"""
import math

# ---- the part: the biggest object on the table, its HIGHEST flat face is the top (top_face.py)
MIN_TOP_HEIGHT = 0.03           # the top face is at least this high above the table (--min-height)
MAX_TOP_HEIGHT = 0.20           # ... and at most this high (--max-height)
FACE_BAND = 0.024               # m, thickness of the slice taken as "the top": the ZED's depth of a plain black top is tilted
                                # and bent by up to 16 mm from home. A lower step must be at least this far below the top
HOME_FACE_TILT = math.radians(25.0)   # how far the top's depth may lean FROM HOME (a black, flat top read 11-13 deg). The real
                                # check (screw_tightening.config.MAX_FACE_TILT, 8 deg) is made again from hover
REFIT_MAX_SHIFT = 0.030         # m, the top measured from hover must be this close to the one from home
MIN_FACE_AREA = 0.0010          # m^2 (10 cm^2): smaller flat patches are not a top face
MIN_FACE_FILL = 0.5             # the face's points must cover this much of their outline (a few coplanar screw heads do not)
OUTLINE_CELL = 0.002            # m, top-down map cell for the outline
OUTLINE_CLOSE = 0.010           # m, gaps this wide in the face (screw holes, missing depth) are closed
MAX_PART_SIZE = 0.140           # m, both sides of the smallest rectangle around the top (parts are <= 120 mm square)
MIN_PART_SIZE = 0.030           # m
TALL_ABOVE = 0.025              # m: points more than this above the top, over the part, are something sticking up ...
TALL_MAX_POINTS = 150           # ... and more than this many of them (stride 4) stop the run
TALL_MARGIN = 0.010             # m around the outline where that is checked

# ---- looking for screws from the hover pose (heads.py)
LOOK_SHIFT = 0.04               # m, view B = view A moved this far sideways (parallax: head height, false heads)
LOOK_FRAMES = 5                 # colour frames per view
MIN_FRAME_SHARE = 0.6           # a head must be found in at least this share of a view's frames
FRAME_MATCH = 0.003             # m, the same head in two frames of one view (head-plane points)
EDGE_MARGIN = 0.008             # m, a head's centre may be this far OUTSIDE the top's outline: the outline from depth
                                # comes out 2-8 mm small (edges lose depth; ring captures: 76-88 mm for a 92 mm top).
                                # Whether a head is really on the part is decided by its height from views A + B
MIN_DEPTH_RISE = -0.015         # m: where the depth image says a "head" is more than this BELOW the top, it is not on the
                                # part (rgbd_capture.npz: table-rail glints next to the ring read -113..-126 mm, real heads
                                # +1..+6 mm). No depth there: not judged (views A + B still decide)
N_PEAKS = 40                    # bright spots tried as extra seeds (besides the Hough circles)
REQUIRE_SOCKET = False          # True: a head must also show a dark hex socket. Off until the captures show the socket
                                # test is reliable on these parts (it is logged either way)
AB_MATCH = 0.006                # m, the same head seen from A and B, cut with the assumed head plane (parallax <= ~3 mm)
MAX_RAY_GAP = 0.0020            # m, the two lines of sight of a real head (nearly) meet. Not tighter: the hand-eye is
                                # view-dependent (cap2 A/B captures, 36 cm apart, other joints: every real head missed by
                                # 2.8-3.6 mm). With B only LOOK_SHIFT away it should be far less; the height test below is
                                # what drops reflections (they triangulate far below the face)
MIN_HEAD_RISE = 0.0015          # m, a real head top is between these heights above the face (a seated one is at 5 mm;
                                # the face from depth can be 1-2 mm off) ...
MAX_HEAD_RISE = 0.025           # ... (a reflection triangulates far below the face; a loose M4x12 stands <= ~17 mm)
MAX_DRIVE_RISE = 0.020          # m: a head higher than this is NOT driven (reported): the screw is barely in its hole.
                                # Lower heads are driven at their MEASURED height (never below the seated 5 mm, which
                                # screw_cell's path checks assume), so a loose screw standing up is not hit on the way down
MAX_SCREWS = 30                 # more heads than this: something is wrong (glare): the run stops

# ---- following the part between screws (follow.py): it is not clamped
MAX_TURN = math.radians(15.0)   # it may turn this much between two looks (user: <= 10 deg)
MAX_SHIFT = 0.025               # m, and its screws' middle may shift this much
FOLLOW_TOL = 0.0025             # m, a head seen again must be this close to where the fitted motion puts it
FOLLOW_FRAMES = 3               # colour frames for each look again
SEARCH_GROW = 0.030             # m, the search area when looking again: the outline grown by this much

# ---- Foxglove
DEBUG_TOPIC = "/screw_anything/debug/compressed"
MARKER_TOPIC = "/screw_anything/markers"
