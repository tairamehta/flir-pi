from __future__ import annotations

import json
import math
import threading
import time
import urllib.request

import numpy as np

CAMERA_FOV_DEG = 55.0
CAMERA_YAW_DEG = 0.0
RADAR_YAW_DEG = 0.0
RADAR_HALF_BEAM_DEG = 30.0
RADAR_MATCH_M = 0.4
RADAR_STILL_S = 4.0
MIN_BOX_HALF_DEG = 3.0
PERSON_RADIUS_M = 0.35
MERGE_M = 0.7
MAX_MARKS = 30
RADAR_URL = "http://127.0.0.1:8001/api/radar"


class RadarClient(threading.Thread):
    def __init__(self, url: str = RADAR_URL):
        super().__init__(daemon=True)
        self.url = url
        self.lock = threading.Lock()
        self.reading: dict | None = None
        self.raw = b""
        self.at = 0.0

    def run(self) -> None:
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=1.5) as reply:
                    raw = reply.read()
                reading = json.loads(raw)
                with self.lock:
                    self.reading, self.raw, self.at = reading, raw, time.time()
            except Exception:
                pass
            time.sleep(0.5)

    def latest(self) -> dict | None:
        with self.lock:
            if time.time() - self.at > 2.5:
                return None
            return self.reading

    def latest_raw(self) -> bytes | None:
        with self.lock:
            return self.raw if time.time() - self.at <= 2.5 else None

    def people(self) -> list[dict]:
        reading = self.latest()
        if not reading or reading.get("status") != "live" or reading.get("simulated"):
            return []
        if reading.get("age_s", 99) > 2.0:
            return []
        return reading.get("people", [])


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def lidar_range(angles: np.ndarray, ranges: np.ndarray, bearing: float, half_width: float) -> float | None:
    near = (np.abs(_wrap(angles - bearing)) <= half_width) & (ranges > 0.15)
    if not np.any(near):
        return None
    return float(np.percentile(ranges[near], 25))


def lidar_bearing(angles: np.ndarray, ranges: np.ndarray, centre: float, half_beam: float,
                  distance: float) -> float | None:
    off = _wrap(angles - centre)
    fits = (np.abs(off) <= half_beam) & (np.abs(ranges - distance) <= RADAR_MATCH_M)
    if not np.any(fits):
        return None
    return float(centre + off[fits][np.argmin(np.abs(off[fits]))])


def locate(scan, camera_boxes: list[dict], image_width: int, radar_people: list[dict]) -> list[dict]:
    found: list[dict] = []
    angles, ranges = scan if scan is not None else (np.array([]), np.array([]))
    used: set[int] = set()
    for box in camera_boxes:
        centre = (box["x"] + box["width"] / 2) / image_width - 0.5
        bearing = math.radians(CAMERA_YAW_DEG - centre * CAMERA_FOV_DEG)
        half = max(math.radians(MIN_BOX_HALF_DEG),
                   math.radians(box["width"] / image_width * CAMERA_FOV_DEG / 2))
        distance = lidar_range(angles, ranges, bearing, half) if len(ranges) else None
        mark = {"bearing": bearing, "distance": distance, "sources": ["camera"],
                "confidence": round(float(box.get("score", 0)), 2)}
        if abs(math.degrees(_wrap(bearing - math.radians(RADAR_YAW_DEG)))) <= RADAR_HALF_BEAM_DEG:
            candidates = [(abs(p["distance_m"] - distance) if distance is not None else 0.0, i)
                          for i, p in enumerate(radar_people) if i not in used]
            if candidates:
                gap, i = min(candidates)
                if distance is None or gap <= RADAR_MATCH_M:
                    used.add(i)
                    mark["sources"].append("radar")
                    mark["distance"] = distance if distance is not None else radar_people[i]["distance_m"]
                    _vitals(mark, radar_people[i])
        if mark["distance"] is not None:
            found.append(mark)
    for i, person in enumerate(radar_people):
        if i in used:
            continue
        bearing = lidar_bearing(angles, ranges, math.radians(RADAR_YAW_DEG),
                                math.radians(RADAR_HALF_BEAM_DEG), person["distance_m"]) if len(ranges) else None
        mark = {"bearing": bearing if bearing is not None else math.radians(RADAR_YAW_DEG),
                "distance": person["distance_m"], "sources": ["radar"],
                "bearing_known": bearing is not None}
        _vitals(mark, person)
        found.append(mark)
    return found


def _vitals(mark: dict, person: dict) -> None:
    for key in ("breathing", "pulse"):
        vital = person.get(key)
        if vital and vital.get("reliable"):
            mark[key + "_per_min"] = vital["per_min"]


class PeopleMap:
    def __init__(self):
        self.marks: list[dict] = []
        self.next_id = 1
        self.last_pose: tuple[float, float, float] | None = None
        self.still_since = time.time()

    def reset(self) -> None:
        self.marks = []
        self.next_id = 1

    def robot_still(self, pose, now: float) -> bool:
        if self.last_pose is None or math.hypot(pose[0] - self.last_pose[0], pose[1] - self.last_pose[1]) > 0.02 \
                or abs(_wrap(pose[2] - self.last_pose[2])) > 0.035:
            self.last_pose = (float(pose[0]), float(pose[1]), float(pose[2]))
            self.still_since = now
        return now - self.still_since >= RADAR_STILL_S

    def update(self, pose, scan, camera_boxes, image_width, radar_people, now: float) -> None:
        radar = radar_people if self.robot_still(pose, now) else []
        for seen in locate(scan, camera_boxes, image_width, radar):
            heading = pose[2] + seen["bearing"]
            x = float(pose[0] + seen["distance"] * math.cos(heading))
            y = float(pose[1] + seen["distance"] * math.sin(heading))
            mark = min(self.marks, key=lambda m: math.hypot(m["x_m"] - x, m["y_m"] - y), default=None)
            if mark is None or math.hypot(mark["x_m"] - x, mark["y_m"] - y) > MERGE_M:
                mark = {"id": self.next_id, "x_m": x, "y_m": y, "first_seen": now, "sources": []}
                self.next_id += 1
                self.marks.append(mark)
            mark["x_m"] = round(0.6 * mark["x_m"] + 0.4 * x, 2)
            mark["y_m"] = round(0.6 * mark["y_m"] + 0.4 * y, 2)
            mark["last_seen"] = now
            mark["sources"] = sorted(set(mark["sources"]) | set(seen["sources"]))
            mark["located"] = seen.get("bearing_known", True)
            for key in ("confidence", "breathing_per_min", "pulse_per_min"):
                if key in seen:
                    mark[key] = seen[key]
        self.marks = sorted(self.marks, key=lambda m: -m["last_seen"])[:MAX_MARKS]

    def people(self, now: float) -> list[dict]:
        out = []
        for mark in self.marks:
            item = {k: v for k, v in mark.items() if k not in ("first_seen", "last_seen")}
            item["seen_s_ago"] = round(now - mark["last_seen"], 1)
            item["in_view"] = item["seen_s_ago"] < 3.0
            out.append(item)
        return out
