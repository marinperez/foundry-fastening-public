"""Every number the screwing cell uses, in one place. Distances in m, speeds in m/s or rad/s."""
import math

# ---- start / end pose of the whole task: joint angles (rad) of the home position
HOME_JOINTS = [1.7712204456329346, 0.5480116605758667, -2.2552692890167236,
               0.10982044041156769, 1.5544768571853638, 3.430391550064087]
HOME_TOLERANCE = math.radians(0.5)      # the run always STARTS by moving to HOME_JOINTS, unless every joint is already this close
HOME_SPEED = 0.2                        # rad/s, fastest joint, for the move home (the 5 cm/s tip cap may slow it)
MAX_HOME_TURN = math.radians(200.0)     # refuse a move home that would turn any joint more than this
# Floor for the path check of the move home, when the ring is not known yet. Measured 2026-12-09: the table is
# ~4.4-5.3 cm below the base_link origin (ring face z 0.048-0.050, 94-101 mm above the table). The value is
# deliberately higher (more cautious). The ring itself is NOT checked on this move.
TABLE_Z = -0.035

# ---- topics (ZED X Mini, left camera, registered to the depth image)
DEPTH_TOPIC = "/camera_1/zed_node/depth/depth_registered"
INFO_TOPIC = "/camera_1/zed_node/depth/camera_info"
COLOR_TOPIC = "/camera_1/zed_node/rgb/color/rect/image/compressed"   # raw images may not reach Python
DEBUG_TOPIC = "/screw_cell/debug/compressed"          # what screw_cell saw (Foxglove image panel)

# ---- part (ring) detection: what worked for the ~97 mm tall ring (see CLAUDE.md)
MIN_TOP_HEIGHT = 0.07
MAX_TOP_HEIGHT = 0.13
PART_FRAMES = 8                         # depth frames averaged
MAX_PART_SPREAD = 0.008                 # frames must agree on the face centre within this (was 0.004; raised 2026-12-10:
                                        # the enclosing-circle fit flips between two answers ~7 mm apart on the part's
                                        # flange side; the centre only places the screw search band, screws are re-measured)
SCREW_AXIS = "vertical"                 # bit axis: "vertical" (base_link z; the ring lies flat on the table) or "table" (median table fit)
MAX_TABLE_TILT = math.radians(3.0)      # the fitted table normal must agree with the screw axis this well (fits: 0.4-2 deg)
MAX_FACE_TILT = math.radians(8.0)       # the fitted ring face must agree this well (its fit leans 3-4 deg: noisy, biased)
SCREW_FRAMES = 5                        # image + depth pairs at hover; median per head (one good frame is enough)
SCREW_MATCH = 0.010                     # a frame whose head is further than this from the median is left out
MAX_SCREW_SPREAD = 0.003                # above this the frames are "noisy": a warning only (the live tracker watches the screw)
EXPECTED_SCREWS = 4

# Screw state check before driving (perception.screw_states, screw_perception.seat_check): two looks at the ring from
# the side, camera at the hover height (~220 mm above the face). Offsets of the CAMERA from the ring centre, along the
# image x / y axes, m. The partner's captures (cap2/*_A / *_B) used 131/-70 and -234/-37 mm; on the robot (11 Dec) the
# far views missed screws (steep view), so 90 mm each way: 180 mm apart, height still to ~0.2 mm (needs < 0.9 mm).
SEAT_VIEW_A = (0.090, -0.050)
SEAT_VIEW_B = (-0.090, -0.050)
SEAT_VIEW_GAP = 0.025                  # the same hole seen from A and B (on the assumed head plane) must be this close
SEAT_MATCH = 0.015                     # a hole from the state check is the cell's screw within this distance
SCREW_CENTERS = "rim"                   # "rim": centre from the head's rim (head_rim, 10 Dec: <= 0.14 mm jitter);
                                        # "hough": the 9 Dec Hough + refine_screw_center centres (up to 3.4 mm jitter)
VISION_TIMEOUT = 20.0                   # s, longest wait for the vision process to work on one frame (normally ~1 s)
SCREW_FALLBACK = True                   # if the detector above finds no group of four: bright_heads (10 Dec) tries
                                        # (top-hat spots + bolt square, independent of the annulus and of a dark face)
# Screws + empty holes (perception.detect_screws_and_holes): the 4 holes are a square on the bolt circle (CAD).
BOLT_RADIUS = 0.030                     # m, centre of the ring to each hole (CAD 59.99 mm across, 42.4 mm between neighbours)
HOLE_TOL = 0.006                        # a head may be this far from its hole in the fitted square (a raised head looks
                                        # shifted sideways, because the camera sees it at an angle)
MAX_PATTERN_OFF = 0.013                 # centre of the square vs the ring centre from depth (that one is up to 8 mm off)
HOLE_MAX_BRIGHT = 0.20                  # a hole with more bright pixels than this (fraction of a screw head) may be a missed
                                        # screw: the frame is rejected instead of calling it empty
HEAD_MIN_CONTRAST = 45.0                # grey levels a screw head must be brighter than the face around it (real heads: 83-126;
                                        # spots bright_heads invents on an empty face: under 10)
RING_RADIUS = 0.046                     # ring_guided_live's annulus: RING_RADIUS x INNER..OUTER around the face centre
RING_INNER = 0.43
RING_OUTER = 0.88

# ---- heights along the screw axis (the face normal)
HOVER_HEIGHT = 0.10                     # bit tip above the face while moving between screws
APPROACH_HEIGHT = 0.004                 # bit tip above the screw head when the tool starts (was 12 mm until 10 Dec: the bit
                                        # spun ~10 s in air; screws ended ~3 mm proud, suspected program time limit)
MAX_TRAVEL = 0.018                      # farthest the tip may go down from the approach point
PAUSE_S = 1.0                           # arm holds this long between motions (session stays open)
SETTLE_S = 1.0                          # tool spin-up while the arm holds, before the feed starts (as screw_down.py)
RETRACT_DISTANCE = 0.05                 # straight up after the screw is tight

# ---- going down onto a screw, watched by the live tracker (10 Dec; see screwing_cell.py and live_align.py)
MAX_TRIES = 3                           # tries per screw (a try that fails goes back to hover); then the screw is skipped
MAX_RING_TURN = math.radians(35.0)      # between two looks from hover: how far the ring may have turned (it pivots about the
                                        # screw being driven, ~23 deg seen 11 Dec). Over 45 deg the screws cannot be told apart.
MAX_RING_FIT = 0.004                    # the 4 heads must still fit the old pattern after that turn + shift this well
MAX_ANCHOR_MOVE = 0.008                 # the screw just driven (pivot) moved less than this in one pairing: that pairing wins, any turn
MAX_RING_SHIFT = 0.040                  # the middle of the 4 heads may have moved this far (replaces MAX_HOVER_SHIFT 18 mm:
                                        # a 23 deg pivot moves the opposite screw 24 mm, which that limit refused)
HEAD_FROM_RAYS = True                   # at ALIGN_HEIGHT: triangulate the head from the tracker's sightings on the way down
                                        # (head_fit.py) and aim/measure heights from it; False = log the fit only
HEAD_FIT_MIN_RAYS = 15                  # ... trusted only with at least this many sightings,
HEAD_FIT_MIN_BASELINE = 0.030           # ... the camera having come down at least this far,
HEAD_FIT_MAX_SIGMA = 0.0006             # ... a height uncertainty under this (100->20 mm: ~0.1-0.4 mm),
HEAD_FIT_MAX_OFFSET = 0.009             # ... and a head at most this far from face + HEAD_HEIGHT (11 Dec logs: 2-6.5 mm higher)
LOST_S = 0.5                            # s without a good sighting = the screw is lost
MAX_SCREW_SHIFT = 0.003                 # a good sighting is at most this far from the centre confirmed at hover
LOCK_S = 4.0                            # s, longest wait for the tracker's first good sighting
TRACKER_SILENT_S = 2.0                  # s without any image processed by the tracker = a fault: the run stops
ALIGN_HEIGHT = 0.020                    # tip above the head where the slow, corrected part of the descent starts
CORRECT_WHILE_LOWERING = False          # False: centre the bit at ALIGN_HEIGHT only, then straight down (as on 9 Dec)
                                        # True: keep correcting sideways all the way down to APPROACH_HEIGHT
AIM_MAX_ERROR = 0.0003                  # False only: at ALIGN_HEIGHT the error must stay under this ...
AIM_SETTLE_S = 1.0                      # ... for this long before the bit goes down
AIM_S = 20.0                            # s, longest time to get there; then the try has failed
FINAL_AIM = True                        # False only: centre again (sideways only) at APPROACH_HEIGHT before the tool starts
FINAL_AIM_MAX_ERROR = 0.00015           # ... until under this for AIM_SETTLE_S (at most CORRECT_S; then check() decides)
FINAL_AIM_DEADBAND = 0.00005            # ... errors under this are left alone (tracker averages when still: ~0.02-0.03 mm noise)
START_MAX_ERROR = 0.001                # the bit must be centred better than this to go down, and to start the screwdriver
CORRECT_S = 10.0                        # s, longest time to get the error under that
LIVE_LOWER_SPEED = 0.002                # m/s, from ALIGN_HEIGHT down to APPROACH_HEIGHT
LIVE_LOWER_S = 60.0                     # s, longest time for that part (normally ~10)

# ---- speeds
JOINT_SPEED = 0.2                       # rad/s, fastest joint, joint-space moves
LOWER_SPEED = 0.02                      # m/s, straight descent from hover height to ALIGN_HEIGHT
FEED_SPEED = 0.0012                     # m/s, tip speed while screwing (M4 pitch 0.7 mm x 100 rpm)
RETRACT_SPEED = 0.02                    # m/s, straight up

# ---- screwdriver: no program selection (MID 0018 is refused by this controller). The tool runs the
# controller's main program on its virtual station: it must be m4x12 slow (100 rpm, clockwise, 2 Nm).
