from __future__ import annotations

import base64
import io
import logging
import math
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None

log = logging.getLogger("slam")

RESOLUTION_M = 0.05
SIZE_M = 30.0
MIN_RANGE_M = 0.15
MAX_RANGE_M = 10.0
HIT = 0.9
MISS = 0.35
LOG_MIN, LOG_MAX = -3.0, 5.0
OCCUPIED = 0.6
WARMUP_SCANS = 1
MIN_QUALITY = 0.12
MIN_MATCH_POINTS = 25
PERSON_CLEAR_M = 0.3
STAGES = (
    (3.0, math.radians(24), math.radians(3), 0.30, 0.10),
    (1.5, math.radians(3), math.radians(1), 0.10, 0.05),
    (1.0, math.radians(1), math.radians(0.25), 0.05, 0.025),
)


def _blur(grid: np.ndarray, sigma: float) -> np.ndarray:
    if cv2 is not None:
        distance = cv2.distanceTransform((grid < 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        return np.exp(-0.5 * (distance / sigma) ** 2).astype(np.float32)
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2).astype(np.float32)
    kernel /= kernel.max()
    out = grid
    for axis in (0, 1):
        padded = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)])
        acc = np.zeros_like(out)
        for k, w in enumerate(kernel):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(k, k + out.shape[axis])
            acc = np.maximum(acc, w * padded[tuple(sl)])
        out = acc
    return out


class Slam:
    def __init__(self, size_m: float = SIZE_M, resolution_m: float = RESOLUTION_M):
        self.res = resolution_m
        self.n = int(size_m / resolution_m)
        self.reset()

    def reset(self) -> None:
        self.log = np.zeros((self.n, self.n), dtype=np.float32)
        self.pose = np.zeros(3)
        self.trail: list[tuple[float, float]] = [(0.0, 0.0)]
        self.scans = 0
        self.lost = 0
        self.quality = 0.0
        self.distance_m = 0.0

    def _cells(self, xy: np.ndarray) -> np.ndarray:
        return np.floor(xy / self.res + self.n / 2).astype(np.int32)

    def update(self, angles: np.ndarray, ranges: np.ndarray) -> None:
        keep = (ranges > MIN_RANGE_M) & (ranges < MAX_RANGE_M)
        angles, ranges = angles[keep], ranges[keep]
        if len(ranges) < MIN_MATCH_POINTS:
            return
        local = np.stack([ranges * np.cos(angles), ranges * np.sin(angles)], axis=1)
        if self.scans >= WARMUP_SCANS:
            pose, quality = self._match(local)
            self.quality = quality
            if quality < MIN_QUALITY:
                self.lost += 1
                return
            self.distance_m += float(np.hypot(*(pose[:2] - self.pose[:2])))
            self.pose = pose
            if np.hypot(*(pose[:2] - np.array(self.trail[-1]))) > 0.05:
                self.trail.append((float(pose[0]), float(pose[1])))
                self.trail = self.trail[-2000:]
        self._integrate(local, ranges)
        self.scans += 1

    def _match(self, local: np.ndarray) -> tuple[np.ndarray, float]:
        ys, xs = np.nonzero(self.log > OCCUPIED)
        if not len(ys):
            return self.pose.copy(), 0.0
        pad = 16
        y0, x0 = max(int(ys.min()) - pad, 0), max(int(xs.min()) - pad, 0)
        y1, x1 = min(int(ys.max()) + pad + 1, self.n), min(int(xs.max()) + pad + 1, self.n)
        occupied = (self.log[y0:y1, x0:x1] > OCCUPIED).astype(np.float32)
        shift_cells = np.array([x0, y0], dtype=np.int32)
        limit = np.array([x1 - x0 - 1, y1 - y0 - 1], dtype=np.int32)
        pose = self.pose.copy()
        score = 0.0
        fields: dict[float, np.ndarray] = {}
        for sigma, turn, turn_step, shift, shift_step in STAGES:
            if sigma not in fields:
                fields[sigma] = _blur(occupied, sigma)
            field = fields[sigma]
            offsets = np.arange(-shift, shift + 1e-9, shift_step)
            ox, oy = np.meshgrid(offsets, offsets)
            off = np.stack([ox.ravel(), oy.ravel()], axis=1)
            penalty = 1.0 - 0.04 * np.hypot(off[:, 0], off[:, 1]) / max(shift, 1e-9)
            best = (-1.0, pose)
            for dth in np.arange(-turn, turn + 1e-9, turn_step):
                th = pose[2] + dth
                c, s = math.cos(th), math.sin(th)
                world = local @ np.array([[c, s], [-s, c]]) + pose[:2]
                cells = self._cells(world[:, None, :] + off[None, :, :]) - shift_cells
                np.clip(cells, 0, limit, out=cells)
                scores = field[cells[..., 1], cells[..., 0]].mean(axis=0)
                scores = scores * penalty * (1.0 - 0.04 * abs(dth) / max(turn, 1e-9))
                k = int(np.argmax(scores))
                if scores[k] > best[0]:
                    best = (float(scores[k]), np.array([pose[0] + off[k, 0], pose[1] + off[k, 1], th]))
            score, pose = best
        pose[2] = (pose[2] + math.pi) % (2 * math.pi) - math.pi
        return pose, score

    def _integrate(self, local: np.ndarray, ranges: np.ndarray) -> None:
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        directions = (local / ranges[:, None]) @ np.array([[c, s], [-s, c]])
        steps = np.arange(0.0, MAX_RANGE_M, self.res * 0.9)
        free = steps[:, None] < (ranges[None, :] - self.res)
        points = self.pose[:2] + steps[:, None, None] * directions[None, :, :]
        cells = self._cells(points[free])
        inside = np.all((cells >= 0) & (cells < self.n), axis=1)
        flat = np.unique(cells[inside, 1] * self.n + cells[inside, 0])
        self.log.ravel()[flat] -= MISS
        ends = self._cells(self.pose[:2] + ranges[:, None] * directions)
        inside = np.all((ends >= 0) & (ends < self.n), axis=1)
        flat = np.unique(ends[inside, 1] * self.n + ends[inside, 0])
        self.log.ravel()[flat] += HIT + MISS
        np.clip(self.log, LOG_MIN, LOG_MAX, out=self.log)

    def _known(self, margin_m: float) -> tuple[int, int, int, int]:
        known = np.argwhere(self.log != 0)
        pad = int(margin_m / self.res)
        if not len(known):
            return self.n // 2 - 40, self.n // 2 + 40, self.n // 2 - 40, self.n // 2 + 40
        y0, x0 = np.maximum(known.min(axis=0) - pad, 0)
        y1, x1 = np.minimum(known.max(axis=0) + pad + 1, self.n)
        return int(y0), int(y1), int(x0), int(x1)

    def grid(self, people: list[dict] = (), margin_m: float = 0.5) -> dict:
        y0, y1, x0, x1 = self._known(margin_m)
        crop = self.log[y0:y1, x0:x1]
        cells = np.full(crop.shape, 50, dtype=np.int8)
        cells[crop == 0] = -1
        cells[crop < -0.2] = 0
        cells[crop > OCCUPIED] = 100
        origin = ((x0 - self.n / 2) * self.res, (y0 - self.n / 2) * self.res)
        reach = int(PERSON_CLEAR_M / self.res)
        for person in people:
            cx = int((person["x_m"] - origin[0]) / self.res)
            cy = int((person["y_m"] - origin[1]) / self.res)
            patch = cells[max(cy - reach, 0):cy + reach + 1, max(cx - reach, 0):cx + reach + 1]
            patch[patch > 0] = 0
        return {
            "resolution_m": self.res, "width": int(crop.shape[1]), "height": int(crop.shape[0]),
            "origin_m": {"x": round(origin[0], 3), "y": round(origin[1], 3)},
            "cells_base64": base64.b64encode(cells.tobytes()).decode(),
        }

    def snapshot(self, scale: int = 3, margin_m: float = 0.5, people: list[dict] = ()) -> tuple[bytes, dict]:
        y0, y1, x0, x1 = self._known(margin_m)
        crop = self.log[y0:y1, x0:x1]
        shade = np.full(crop.shape, 60, dtype=np.uint8)
        shade[crop < -0.2] = 235
        shade[crop > OCCUPIED] = 0
        rgb = np.stack([shade] * 3, axis=2)
        rgb[(crop >= -0.2) & (crop <= OCCUPIED) & (crop != 0)] = (120, 120, 120)
        rgb[crop > OCCUPIED] = (255, 190, 60)
        rgb[crop < -0.2] = (38, 44, 52)
        rgb[crop == 0] = (17, 17, 17)
        img = Image.fromarray(rgb[::-1]).resize((crop.shape[1] * scale, crop.shape[0] * scale), Image.NEAREST)
        draw = ImageDraw.Draw(img)
        height = crop.shape[0]

        def px(x: float, y: float) -> tuple[float, float]:
            cx = x / self.res + self.n / 2 - x0
            cy = y / self.res + self.n / 2 - y0
            return cx * scale, (height - cy) * scale

        if len(self.trail) > 1:
            draw.line([px(*p) for p in self.trail], fill=(90, 200, 255), width=2)
        for person in people:
            ux, uy = px(person["x_m"], person["y_m"])
            q = scale * 4
            colour = (255, 90, 200) if person.get("in_view") else (150, 80, 130)
            draw.ellipse([ux - q, uy - q, ux + q, uy + q], outline=colour, width=3)
            draw.text((ux + q + 2, uy - q), f"P{person['id']}", fill=colour)
        x, y, th = self.pose
        cx, cy = px(x, y)
        r = max(5, scale * 3)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 255, 120))
        draw.line([cx, cy, cx + 2.2 * r * math.cos(th), cy - 2.2 * r * math.sin(th)], fill=(0, 255, 120), width=3)
        out = io.BytesIO()
        img.save(out, format="PNG")
        meta = {
            "resolution_m": self.res,
            "width_m": round(crop.shape[1] * self.res, 2),
            "height_m": round(crop.shape[0] * self.res, 2),
            "origin_m": [round(float(x0 - self.n / 2) * self.res, 2), round(float(y0 - self.n / 2) * self.res, 2)],
            "image_scale": scale,
            "pose": {"x_m": round(float(x), 3), "y_m": round(float(y), 3),
                     "heading_deg": round(math.degrees(th), 1), "heading_rad": round(float(th), 4)},
            "trail_m": [[round(px_, 2), round(py_, 2)] for px_, py_ in self.trail[-400:]],
            "mapped_area_m2": round(float(np.count_nonzero(self.log < -0.2)) * self.res ** 2, 1),
            "walls_m": round(float(np.count_nonzero(self.log > OCCUPIED)) * self.res, 1),
            "distance_travelled_m": round(self.distance_m, 2),
            "match_quality": round(self.quality, 2),
            "scans_used": self.scans,
            "scans_rejected": self.lost,
        }
        return out.getvalue(), meta


class Mapper(threading.Thread):
    def __init__(self, lidar, people_map=None, camera_people=None, radar_people=None):
        super().__init__(daemon=True)
        self.lidar = lidar
        self.people_map = people_map
        self.camera_people = camera_people or (lambda: ([], 160))
        self.radar_people = radar_people or (lambda: [])
        self.grid_data: dict = {}
        self.version = 0
        self.slam = Slam()
        self.lock = threading.Lock()
        self.png = b""
        self.meta: dict = {"status": "waiting for the lidar"}
        self._reset = False

    def reset(self) -> None:
        self._reset = True

    def run(self) -> None:
        seq = 0
        last_render = 0.0
        while True:
            seq, scan = self.lidar.wait_scan(seq)
            if self._reset:
                self.slam.reset()
                if self.people_map:
                    self.people_map.reset()
                self._reset = False
                last_render = 0.0
            if scan is None:
                continue
            started = time.monotonic()
            try:
                self.slam.update(*scan)
            except Exception as e:
                log.warning("mapping step failed: %.100r", e)
                continue
            took = time.monotonic() - started
            if time.monotonic() - last_render >= 0.5:
                now = time.time()
                people: list[dict] = []
                if self.people_map:
                    try:
                        boxes, image_width = self.camera_people()
                        self.people_map.update(self.slam.pose, scan, boxes, image_width, self.radar_people(), now)
                        people = self.people_map.people(now)
                    except Exception as e:
                        log.warning("people step failed: %.100r", e)
                png, meta = self.slam.snapshot(people=people)
                grid = self.slam.grid(people)
                meta["people"] = people
                meta["status"] = "ok" if self.slam.scans >= WARMUP_SCANS else "starting"
                meta["step_ms"] = round(took * 1000)
                meta["updated"] = time.time()
                with self.lock:
                    self.png, self.meta = png, meta
                    self.version += 1
                    self.grid_data = {**grid, "version": self.version}
                last_render = time.monotonic()

    def info(self) -> dict:
        with self.lock:
            return dict(self.meta)

    def grid(self) -> dict:
        with self.lock:
            meta = {k: v for k, v in self.meta.items() if k not in ("image_scale", "width_m", "height_m", "origin_m")}
            body = {**meta, **self.grid_data}
        if body.get("updated"):
            body["age_s"] = round(time.time() - body["updated"], 1)
        return body

    def image(self) -> bytes:
        with self.lock:
            return self.png
