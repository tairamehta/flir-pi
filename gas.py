from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("gas")

PIN = 17
POLL_SECONDS = 0.1
CONFIRM_READS = 3


class GasWorker(threading.Thread):
    def __init__(self, pin: int = PIN, fake: bool = False):
        super().__init__(daemon=True)
        self.pin, self.fake = pin, fake
        self.lock = threading.Lock()
        self.started = time.time()
        self.state = {"connected": False, "status": "starting", "pin": pin,
                      "gas_detected": False, "detections": 0, "last_detected": None}

    def _set(self, **fields) -> None:
        with self.lock:
            self.state = {**self.state, **fields}

    def info(self) -> dict:
        with self.lock:
            state = dict(self.state)
        now = time.time()
        state["running_s"] = round(now - self.started)
        if state["last_detected"]:
            state["last_detected_s_ago"] = round(now - state["last_detected"], 1)
        return state

    def _reader(self):
        if self.fake:
            return lambda: int(time.time()) % 40 < 6
        from gpiozero import DigitalInputDevice
        device = DigitalInputDevice(self.pin, pull_up=None, active_state=False)
        return lambda: bool(device.value)

    def run(self) -> None:
        try:
            read = self._reader()
        except Exception as e:
            log.warning("gas sensor unavailable: %.100r", e)
            self._set(status="no GPIO on this computer")
            return
        self._set(connected=True, status="ok")
        log.info("gas sensor on GPIO %d", self.pin)
        streak, current = 0, False
        while True:
            try:
                value = read()
            except Exception as e:
                self._set(connected=False, status=f"read failed: {e!r:.60}")
                time.sleep(1)
                continue
            streak = streak + 1 if value != current else 0
            if streak >= CONFIRM_READS:
                current, streak = value, 0
                with self.lock:
                    detections = self.state["detections"] + (1 if current else 0)
                self._set(gas_detected=current, detections=detections, connected=True, status="ok",
                          **({"last_detected": time.time()} if current else {}))
                log.info("gas %s", "DETECTED" if current else "cleared")
            elif current:
                self._set(last_detected=time.time())
            time.sleep(POLL_SECONDS)
