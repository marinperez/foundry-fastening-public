"""The helper process that does the heavy image work (ring fit, screw detection, debug drawing).

Why: Python runs one thread at a time per process, so image work done next to the 200 Hz arm stream had to keep
taking turns with it (a frame took 4-5 s instead of ~1 s). In its own process it gets its own CPU core.

  worker = VisionProcess(); worker.start()      # before the control session opens (loading takes a few seconds)
  worker.wait_ready()
  answer = worker.run(function, *arguments)     # blocks: in a session call it through mover.hold_during
  worker.close()

`function` must be a plain module-level function with no ROS calls; arguments and answer are copied between the
processes. A RuntimeError in the function (e.g. "the ring is not in the image") comes back as TryAgain. If the helper
has a bug, crashes or takes longer than config.VISION_TIMEOUT, run() raises a plain RuntimeError and the run stops. It never falls back to doing the work in the streaming process.
"""
import multiprocessing
import signal
import traceback

from screw_tightening import config
from screw_tightening.errors import TryAgain

START_TIMEOUT = 30.0      # s, for the helper to load its libraries


def _serve(pipe):
    """The helper: wait for (function, arguments), send back ("ok", answer) or ("error", text)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl-C is for the main program, which then closes us
    try:
        from screw_tightening import perception       # noqa: F401  load the libraries now, not at the first image
        pipe.send(("ready", None))
        while True:
            function, args = pipe.recv()
            try:
                reply = ("ok", function(*args))
            except RuntimeError as error:             # an expected failure, e.g. "the ring is not in the image"
                reply = ("not seen", str(error))
            except Exception:
                reply = ("error", "vision process:\n" + traceback.format_exc())
            pipe.send(reply)
    except (EOFError, OSError):
        pass                                          # the main program has gone: stop too


class VisionProcess:
    def __init__(self):
        # "spawn" = a fresh Python: copying this one ("fork") would copy its ROS threads and sockets too
        context = multiprocessing.get_context("spawn")
        self.pipe, self._far_end = context.Pipe()
        self.process = context.Process(target=_serve, args=(self._far_end,), daemon=True, name="screw_cell_vision")

    def start(self):
        self.process.start()
        self._far_end.close()                         # only the helper holds it now, so we notice if it dies

    def wait_ready(self):
        self._receive(START_TIMEOUT)

    def run(self, function, *args):
        try:
            self.pipe.send((function, args))
        except OSError:
            raise RuntimeError("the vision process has died; stopping") from None
        status, answer = self._receive(config.VISION_TIMEOUT)
        if status == "not seen":
            raise TryAgain(answer)
        if status == "error":
            raise RuntimeError(answer)
        return answer

    def _receive(self, timeout):
        try:
            if self.pipe.poll(timeout):
                return self.pipe.recv()
        except (EOFError, OSError):
            raise RuntimeError("the vision process has died; stopping") from None
        self.close()                                  # or a late answer would be taken for the next one
        raise RuntimeError(f"the vision process did not answer in {timeout:.0f} s; stopping")

    def close(self):
        if self.process.is_alive():
            self.process.kill()
