from __future__ import annotations

import glob
import logging
import math
import sys
import threading
import time

import numpy as np

log = logging.getLogger("lidar")

PORT_GLOBS = ("/dev/serial/by-id/*CP2102_USB*", "/dev/cu.usbserial-0001")
BAUDS = (115200, 256000) if sys.platform == "darwin" else (115200, 256000, 460800, 1000000)
CMD_STOP = b"\xa5\x25"
CMD_SCAN = b"\xa5\x20"
CMD_INFO = b"\xa5\x50"
CMD_HEALTH = b"\xa5\x52"
MOTOR_PWM = 660
HEALTH = {0: "good", 1: "warning", 2: "error"}
SCAN_SECONDS = 0.12
MIN_POINTS = 40


def model_name(model: int) -> str:
    major = model >> 4
    if major < 4:
        return f"RPLIDAR A{major}"
    if major < 6:
        return "RPLIDAR C series"
    if major < 9:
        return "RPLIDAR S series"
    return f"RPLIDAR model {model:#04x}"


def find_port() -> str | None:
    for pattern in PORT_GLOBS:
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return None


class LidarBase(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.cond = threading.Condition()
        self.seq = 0
        self.scan: tuple[np.ndarray, np.ndarray] | None = None
        self.state = {"connected": False, "status": "starting"}
        self._times: list[float] = []

    def _set(self, **fields) -> None:
        with self.cond:
            self.state = {**self.state, **fields}

    def _publish(self, angles: np.ndarray, ranges: np.ndarray) -> None:
        now = time.time()
        self._times = [t for t in self._times if now - t < 3.0] + [now]
        with self.cond:
            self.scan = (angles, ranges)
            self.seq += 1
            self.state = {**self.state, "connected": True, "status": "ok", "updated": now,
                          "points": int(np.count_nonzero(ranges > 0)),
                          "scans_per_s": round(len(self._times) / 3.0, 1)}
            self.cond.notify_all()

    def wait_scan(self, seq: int, timeout: float = 2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout=timeout)
            return self.seq, self.scan

    def info(self) -> dict:
        with self.cond:
            state = dict(self.state)
        if state.get("updated"):
            state["age_s"] = round(time.time() - state["updated"], 1)
            if state["age_s"] > 3:
                state["connected"] = False
        return state

    def points(self) -> dict:
        with self.cond:
            scan = self.scan
        if scan is None:
            return {"points": []}
        angles, ranges = scan
        keep = ranges > 0
        return {"points": [[round(math.degrees(a) % 360, 1), round(float(r), 3)]
                           for a, r in zip(angles[keep], ranges[keep])]}


class LidarWorker(LidarBase):
    def __init__(self, port: str | None = None):
        super().__init__()
        self.port = port

    def run(self) -> None:
        try:
            import serial
        except ImportError:
            self._set(status="serial library missing")
            return
        while True:
            port = self.port or find_port()
            if port is None:
                self._set(connected=False, status="no lidar plugged in")
                time.sleep(3)
                continue
            try:
                self._stream(serial, port)
            except Exception as e:
                log.warning("lidar link dropped: %.100r", e)
                self._set(connected=False, status="reconnecting")
            time.sleep(2.0)

    def _identify(self, serial, port: str):
        for baud in BAUDS:
            ser = serial.Serial()
            ser.port = port
            ser.baudrate = baud
            ser.timeout = 0.8
            ser.dtr = False
            ser.rts = False
            ser.open()
            try:
                for _ in range(3):
                    ser.write(CMD_STOP)
                    time.sleep(0.3)
                    ser.reset_input_buffer()
                    ser.write(CMD_INFO)
                    reply = ser.read(27)
                    if len(reply) == 27 and reply[:2] == b"\xa5\x5a":
                        return ser, baud, reply[7:]
            except Exception:
                ser.close()
                raise
            ser.close()
        return None, None, None

    def _stream(self, serial, port: str) -> None:
        ser, baud, info = self._identify(serial, port)
        if ser is None:
            self._set(connected=False, port=port,
                      status="adapter found but the lidar is not answering (check its wiring)")
            time.sleep(5)
            return
        try:
            ser.write(CMD_HEALTH)
            health = ser.read(10)
            self._set(port=port, baud=baud, model=model_name(info[0]),
                      firmware=f"{info[2]}.{info[1]:02d}", serial=info[4:20].hex(),
                      health=HEALTH.get(health[7] if len(health) == 10 else -1, "unknown"),
                      status="spinning up")
            log.info("%s on %s at %d baud", model_name(info[0]), port, baud)
            pwm = bytes([0xA5, 0xF0, 2, MOTOR_PWM & 0xFF, MOTOR_PWM >> 8])
            checksum = 0
            for b in pwm:
                checksum ^= b
            ser.write(pwm + bytes([checksum]))
            time.sleep(1.0)
            ser.reset_input_buffer()
            ser.write(CMD_SCAN)
            if ser.read(7)[:2] != b"\xa5\x5a":
                raise IOError("no reply to the scan command")
            self._read(ser)
        finally:
            try:
                ser.write(CMD_STOP)
            except Exception:
                pass
            ser.close()

    def _read(self, ser) -> None:
        buf = b""
        angles: list[float] = []
        ranges: list[float] = []
        started = time.monotonic()
        turns: list[float] = []
        empty = 0
        while True:
            chunk = ser.read(max(5, ser.in_waiting))
            if not chunk:
                empty += 1
                if empty > 3:
                    raise IOError("lidar stopped sending")
                continue
            empty = 0
            buf += chunk
            i = 0
            while i + 5 <= len(buf):
                b0, b1 = buf[i], buf[i + 1]
                if (b0 & 1) == ((b0 >> 1) & 1) or not b1 & 1:
                    i += 1
                    continue
                if b0 & 1:
                    now = time.monotonic()
                    turns = [t for t in turns if now - t < 3.0] + [now]
                    if now - started >= SCAN_SECONDS:
                        if len(angles) >= MIN_POINTS:
                            order = np.argsort(angles)
                            self.state["turns_per_s"] = round(len(turns) / 3.0, 1)
                            self._publish(np.array(angles)[order], np.array(ranges)[order])
                        angles, ranges, started = [], [], now
                angle = ((buf[i + 2] << 8 | b1) >> 1) / 64.0
                angles.append(-math.radians(angle))
                ranges.append((buf[i + 4] << 8 | buf[i + 3]) / 4000.0)
                i += 5
            buf = buf[i:]


ROOM = [
    (-4, -3, 5, -3), (5, -3, 5, 4), (5, 4, -4, 4), (-4, 4, -4, -3),
    (1, -3, 1, -0.5), (1, 1.0, 1, 4),
    (-2.5, 1.5, -1.5, 1.5), (-1.5, 1.5, -1.5, 2.5), (-1.5, 2.5, -2.5, 2.5), (-2.5, 2.5, -2.5, 1.5),
    (3, -1.5, 3.8, -1.5), (3.8, -1.5, 3.8, -0.9), (3.8, -0.9, 3, -0.9), (3, -0.9, 3, -1.5),
    (-4, -1, -2.8, -1),
]
ROUTE = [(-1, -1.5), (0, 0.2), (2.5, 0.3), (3.8, 2.5), (2, 2.8), (2.3, 0.3), (0, 0.2), (-3, 0.2), (-2.6, -2)]


def raycast(x: float, y: float, world_angles: np.ndarray, segments: np.ndarray, max_range: float) -> np.ndarray:
    dx, dy = np.cos(world_angles)[:, None], np.sin(world_angles)[:, None]
    ax, ay = segments[:, 0][None, :] - x, segments[:, 1][None, :] - y
    sx, sy = (segments[:, 2] - segments[:, 0])[None, :], (segments[:, 3] - segments[:, 1])[None, :]
    denom = dx * sy - dy * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ax * sy - ay * sx) / denom
        u = (ax * dy - ay * dx) / denom
    t = np.where((np.abs(denom) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    hit = t.min(axis=1)
    return np.where(hit < max_range, hit, 0.0)


class FakeLidar(LidarBase):
    def __init__(self, rate_hz: float = 7.0, speed_m_s: float = 0.35, realtime: bool = True):
        super().__init__()
        self.rate_hz, self.speed, self.realtime = rate_hz, speed_m_s, realtime
        self.segments = np.array(ROOM, dtype=float)
        self.angles = -np.radians(np.arange(0, 360, 1.5))
        self.rng = np.random.default_rng(3)
        self.truth = (ROUTE[0][0], ROUTE[0][1], 0.0)
        self.state.update(model="simulated lidar", health="good")

    def poses(self):
        x, y = ROUTE[0]
        heading = math.atan2(ROUTE[1][1] - y, ROUTE[1][0] - x)
        step = self.speed / self.rate_hz
        turn = math.radians(60) / self.rate_hz
        while True:
            for tx, ty in ROUTE[1:] + ROUTE[:1]:
                want = math.atan2(ty - y, tx - x)
                while abs(d := (want - heading + math.pi) % (2 * math.pi) - math.pi) > 1e-3:
                    heading += max(-turn, min(turn, d))
                    yield x, y, heading
                while (dist := math.hypot(tx - x, ty - y)) > 1e-3:
                    move = min(step, dist)
                    x, y = x + move * math.cos(heading), y + move * math.sin(heading)
                    yield x, y, heading

    def scan_at(self, x: float, y: float, heading: float) -> tuple[np.ndarray, np.ndarray]:
        ranges = raycast(x, y, self.angles + heading, self.segments, 12.0)
        ranges = np.where(ranges > 0, ranges + self.rng.normal(0, 0.01, len(ranges)), 0.0)
        ranges[self.rng.random(len(ranges)) < 0.03] = 0.0
        order = np.argsort(self.angles)
        return self.angles[order], ranges[order]

    def run(self) -> None:
        for x, y, heading in self.poses():
            self.truth = (x, y, heading)
            self._publish(*self.scan_at(x, y, heading))
            if self.realtime:
                time.sleep(1 / self.rate_hz)
