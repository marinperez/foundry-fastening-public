"""Watch the screw / empty-hole detection live. Only looks: never moves the arm, never starts the screwdriver.

    ros2 run screw_tightening holes_view

Foxglove image panel: /screw_holes/debug/compressed  (green S<id> = screw, orange H<id> = empty hole).
The arm must stand still with the whole ring in view, about 0.2-0.3 m above it. Ctrl-C stops it.
"""
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

from screw_tightening import config
from screw_tightening.perception import Camera, _holes_job, detect_part


class Watcher:
    """The few things Camera needs from the arm's Mover, without any of the moving."""

    def __init__(self):
        self.node = Node("holes_view")
        self.tf_node = Node("holes_view_tf")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.tf_node, spin_thread=True)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=max(0.0, min(0.02, end - time.monotonic())))

    def compute(self, function):
        return function()


class InProcess:
    """Stands in for the vision process: the arm is not streamed here, so plain calls are fine."""

    def run(self, function, *args):
        return function(*args)


def watch(watcher, camera, log):
    part, misses, known = None, 0, None             # known: {id: angle} of the last good frame, so IDs stick
    while rclpy.ok():
        try:
            if part is None:
                part = detect_part(camera)
                log.info(f"ring found, centre {np.round(part.center, 3)}")
            image = camera.grab_color()
            depth, R, t = camera.grab_depth()
            holes, text, jpeg = camera.compute(_holes_job, image, depth.shape, camera.K, R, t, part,
                                                known)
        except RuntimeError as error:
            if not rclpy.ok():                       # Ctrl-C
                return
            log.warn(str(error))
            part = None
            watcher.spin_for(1.0)
            continue
        camera.publish_debug(jpeg)
        if holes is None:
            log.warn(text)
            misses += 1
            if misses >= 5:                          # arm or ring moved? find the ring again
                part, misses = None, 0
            continue
        misses, known = 0, {h.id: h.angle_deg for h in holes}
        log.info(text + ": " + ", ".join(
            f"{h.id}={h.kind.upper()}{' (rough)' if h.rough else ''} "
            f"({h.point[0]:.3f}, {h.point[1]:.3f}, {h.point[2]:.3f})" for h in holes))
        watcher.spin_for(0.5)


def main():
    rclpy.init()
    config.DEBUG_TOPIC = "/screw_holes/debug/compressed"      # not the one screw_cell draws on
    watcher = Watcher()
    log = watcher.node.get_logger()
    try:
        camera = Camera(watcher, InProcess())
        camera.wait_ready()
        log.info("Looking... (Ctrl-C to stop; image on /screw_holes/debug/compressed)")
        watch(watcher, camera, log)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as error:
        if rclpy.ok():
            log.error(str(error))
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
