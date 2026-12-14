"""Atlas Copco screwdriver: start / stop (charuco_servo's Screwdriver) and a live "tightening done" signal.

The Power Focus runs its own main program (m4x12 slow: 100 rpm, stops itself at 0.2 Nm). This module adds
`ResultWatcher`, which subscribes to tightening results (Open Protocol MID 0060) so the arm knows the
moment the tool reports a result and can stop feeding. Only the *arrival* of a result is taken from the
subscription; the numbers (torque, OK / NOT OK) are read with the proven last-tightening request
(`Screwdriver.last_tightening`, MID 0064).
"""
import socket
import threading
import time

from charuco_servo.charuco_screwing import (   # noqa: F401  (re-exported for the cell)
    HEADER_LENGTH, OPEN_PROTOCOL_PORT, Screwdriver, tightening_host)

KEEPALIVE_S = 5.0     # the controller drops a silent connection after ~15 s


def frame(mid, revision="001", data=""):
    """One Open Protocol message: 20-char header, data, NUL."""
    header = f"{HEADER_LENGTH + len(data):04d}{mid}{revision}".ljust(HEADER_LENGTH)
    return (header + data).encode() + b"\x00"


def parse_result(message):
    """Torque, angle and status from a MID 0061 revision 1 message (header included, NUL removed).

    Returns a dict, or None if the fields are not where revision 1 puts them. Torques in Nm, angles in deg."""
    d = message[HEADER_LENGTH:].decode(errors="replace")
    fields = {"09": 87, "10": 90, "11": 93, "12": 96, "13": 104, "14": 112, "15": 120, "19": 149, "20": 156}
    if len(d) < 175 or any(d[at - 2:at] != fid for fid, at in fields.items()):
        return None
    status = {"0": "low", "1": "OK", "2": "high"}
    return {"ok": d[87] == "1", "torque_status": status.get(d[90], d[90]), "angle_status": status.get(d[93], d[93]),
            "torque_min": int(d[96:102]) / 100, "torque_max": int(d[104:110]) / 100,
            "torque_target": int(d[112:118]) / 100, "torque": int(d[120:126]) / 100,
            "angle": int(d[149:154]), "timestamp": d[156:175]}


class ResultWatcher:
    """Background connection that sets `arrived` whenever the controller sends a tightening result.

    Each result is also logged the moment it arrives (torque, angle, status, and how long the tool had been
    running since `mark_start()`), and kept in `results`."""

    def __init__(self, host, log=None):
        self.host = host
        self.log = log                       # a ROS logger (thread-safe); None = print
        self.arrived = threading.Event()     # a result came in since the last clear()
        self.lost = threading.Event()        # the connection died: we can no longer see results
        self.results = []                    # every parsed result, with "run_s" = seconds since mark_start()
        self.started_at = None
        self._stop = threading.Event()
        self._sock = None
        self._thread = None

    def mark_start(self):
        """Call just before the tool is started: results report the time since then."""
        self.started_at = time.monotonic()

    def _report(self, message):
        now = time.monotonic()
        run_s = None if self.started_at is None else now - self.started_at
        result = parse_result(message)
        took = "?" if run_s is None else f"{run_s:.1f} s"
        if result is None:
            text = f"SCREWDRIVER RESULT after {took} (could not read the fields): {message!r}"
        else:
            result["run_s"] = run_s
            self.results.append(result)
            text = (f"SCREWDRIVER RESULT after {took} of running: {'OK' if result['ok'] else 'NOT OK'}, "
                    f"torque {result['torque']:.2f} Nm ({result['torque_status']}; target {result['torque_target']:.2f}, "
                    f"limits {result['torque_min']:.2f}-{result['torque_max']:.2f}), angle {result['angle']} deg "
                    f"({result['angle'] / 360:.1f} turns, {result['angle_status']}), controller time {result['timestamp']}")
        if self.log is not None:
            self.log.info(text)
        else:
            print(text, flush=True)

    def start(self):
        """Connect and subscribe. Raises RuntimeError if the controller does not accept."""
        self._sock = socket.create_connection((self.host, OPEN_PROTOCOL_PORT), timeout=5)
        self._expect("0002", frame("0001", revision="003"), "start communication")
        self._expect("0005", frame("0060"), "subscribe to tightening results")
        self._sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def _expect(self, reply_mid, message, what):
        self._sock.sendall(message)
        reply = b""
        while not reply.endswith(b"\x00"):
            chunk = self._sock.recv(4096)
            if not chunk:
                break
            reply += chunk
        if reply[4:8].decode(errors="replace") != reply_mid:
            self.close()
            raise RuntimeError(f"screwdriver: could not {what}: {reply!r}")

    def should_stop(self):
        """For the arm: stop feeding when a result arrived or we can no longer see them."""
        return self.arrived.is_set() or self.lost.is_set()

    def _listen(self):
        buffer, last_ping = b"", time.monotonic()
        while not self._stop.is_set():
            try:
                chunk = self._sock.recv(4096)
                if not chunk:
                    self.lost.set()
                    return
                buffer += chunk
            except socket.timeout:
                pass
            except OSError:
                self.lost.set()
                return
            try:
                while b"\x00" in buffer:
                    message, buffer = buffer.split(b"\x00", 1)
                    if message[4:8] == b"0061":                 # tightening result
                        self._sock.sendall(frame("0062"))       # acknowledge it
                        self.arrived.set()                      # first: the arm stops feeding at once
                        try:
                            self._report(message)
                        except Exception as error:              # logging must never break the watcher
                            print(f"screwdriver result: could not log it ({error})", flush=True)
                if time.monotonic() - last_ping > KEEPALIVE_S:
                    self._sock.sendall(frame("9999"))
                    last_ping = time.monotonic()
            except OSError:
                self.lost.set()
                return

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.sendall(frame("0003"))     # stop communication
            except OSError:
                pass
            self._sock.close()
            self._sock = None


def stop_tool(driver, log):
    """Disable the tool (MID 0042). Retries; shouts if it still fails. Returns True if it stopped."""
    for attempt in range(3):
        try:
            driver.stop()
            log.info("Screwdriver stopped.")
            return True
        except Exception as error:
            last = attempt == 2
            log.error(f"FAILED to stop the screwdriver ({error}); "
                      f"{'RELEASE THE TRIGGER / E-STOP NOW' if last else 'retrying'}")
            time.sleep(0.3)
    return False
