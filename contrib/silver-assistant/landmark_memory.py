"""Short visual memory for a single ground waypoint. No I/O or input backend."""
from collections import deque
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

MAX_AGE = 300.
MAX_VIEWS = 48


def describe(frame):
    """Only describe the static play area of a normalized game-window frame."""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[0] < 975
            or frame.shape[1] != 1920 or frame.shape[2] not in (3, 4)):
        return None
    small = cv2.resize(frame[:975, :, :3], (960, 488), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 6)).apply(gray)
    mask = np.zeros_like(gray)
    mask[62:414, 191:820] = 255
    mask[104:, :440] = 0         # player, quest tracker
    mask[210:345, 430:705] = 0   # interaction prompts
    orb = cv2.ORB_create(nfeatures=1152, fastThreshold=9)
    points, descriptors = orb.detectAndCompute(gray, mask)
    if descriptors is None or len(points) < 64:
        return None
    return np.float32([p.pt for p in points]), descriptors


def same_view(a, b):
    """Require distinct correspondences, a consistent transform and broad support."""
    if a is None or b is None:
        return False
    x, left = a
    y, right = b
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(left, right, k=2)
    best = {}
    for m, n in matches:
        if m.distance < .735 * n.distance and m.distance < 64:
            old = best.get(m.trainIdx)
            if old is None or m.distance < old.distance:
                best[m.trainIdx] = m
    if len(best) < 64:
        return False
    u = np.float32([x[m.queryIdx] for m in best.values()])
    v = np.float32([y[m.trainIdx] for m in best.values()])
    mat, ok = cv2.estimateAffinePartial2D(u, v, ransacReprojThreshold=3.)
    if mat is None or ok is None or int(ok.sum()) < max(64, .40 * len(best)):
        return False
    if not (np.linalg.norm(mat[:, :2] - np.eye(2)) < .16
            and np.linalg.norm(mat @ [480, 244, 1] - [480, 244]) <= 84):
        return False
    keep = ok.ravel().astype(bool)
    return all(len(set(map(tuple, a[keep].astype(int) // 110))) >= 4 for a in (u, v))


@dataclass
class Visit:
    pose: object
    view: object
    at: float
    # Outgoing action and measured result, never inferred from neighbouring frames.
    step: tuple | None = None


@dataclass(frozen=True)
class Return:
    matched: bool = False
    exits: tuple = ()
    stalled: tuple = ()


def departure(history, start, step):
    """An exit must be traced from consecutive measured walking steps."""
    origin = history[start].pose
    for j in range(start+1, len(history)):
        if history[j-1].step is None:
            return None
        q = history[j].pose
        length = origin.distance(q)
        if length >= step:
            return (q.x - origin.x)/length, (q.y - origin.y)/length
    return None


class ViewTrail:
    """An observed edge has a direction. Do not invent its reverse or merge floors."""
    def __init__(self, clock):
        self.clock = clock
        self.frames = deque(maxlen=MAX_VIEWS)
        self._cached = None

    def clear(self):
        self.frames.clear()
        self._cached = None

    def see(self, p, frame):
        now = self.clock()
        if self.frames:
            last = self.frames[-1]
            if not 0 <= now - last.at < 90 or last.pose.distance(p) > 26:
                self.clear()
        self.frames.append(Visit(p, describe(frame), now))
        self._cached = None

    def moved(self, p, q, axis):
        if self.frames and self.frames[-1].pose is not q:
            self.clear()
        if len(self.frames) < 2:
            return
        prev, cur = self.frames[-2], self.frames[-1]
        if prev.pose is p and cur.pose is q:
            prev.step = (axis, q.x - p.x, q.y - p.y)
            self._cached = None

    def after_jump(self, p, q):
        """Only retain earlier observations if the landing matches the takeoff."""
        if len(self.frames) < 2:
            return
        prev, cur = self.frames[-2], self.frames[-1]
        if (prev.pose is not p or cur.pose is not q or p.distance(q) >= 1.6
                or abs((p.angle - q.angle + 180) % 360 - 180) > 4
                or not same_view(cur.view, prev.view)):
            self.clear()
            return
        # Keep the new frame. A failed jump is not a walking edge.
        self.frames.pop()
        self.frames.pop()
        self.frames.append(cur)
        self._cached = None

    def recall(self, p, step):
        if not self.frames or self.frames[-1].pose is not p:
            return Return()
        now = self.clock()
        cur = self.frames[-1]
        if not 0 <= now - cur.at < 90 or cur.view is None:
            return Return()
        if self._cached is not None:
            return self._cached
        # Require an actual excursion since the visit. Turning or shuffling
        # beside a wall cannot by itself create a second visit.
        history = list(self.frames)
        far = 0.
        matched = False
        exits, stalled, passed = [], [], []
        for i in range(len(history) - 2, -1, -1):
            old = history[i]
            if not 0 <= now - old.at < MAX_AGE:
                continue
            d = old.pose.distance(p)
            far = max(far, d)
            if (far < step * 1.65 or d > step * .50 or old.step is None
                    or abs((p.angle - old.pose.angle + 180) % 360 - 180) > 8
                    or not same_view(cur.view, old.view)):
                continue
            matched = True
            exit_axis = departure(history, i, step)
            if exit_axis is not None:
                vx, vy = exit_axis
                if not any(x*vx + y*vy > .85 for x, y in exits):
                    exits.append(exit_axis)
            # A directly observed failed push needs no guess about the
            # unrecorded part of an excursion or the way back.
            axis, dx, dy = old.step
            ahead = dx * axis[0] + dy * axis[1]
            # A newer successful passage supersedes an earlier failed push.
            if ahead >= 2.5:
                passed.append(axis)
            elif hypot(dx, dy) < 1.6 and ahead < 1.25:
                if not any(axis[0]*x + axis[1]*y > .92 for x, y in passed + stalled):
                    stalled.append(axis)
        self._cached = Return(matched, tuple(exits), tuple(stalled))
        return self._cached
