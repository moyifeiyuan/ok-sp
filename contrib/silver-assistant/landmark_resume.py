"""Short resumable ground navigation memory. No pictures, external service or input."""
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
import pywintypes
import win32crypt

from atlas_cv import Fix
from landmark_memory import Visit, same_view, MAX_AGE, MAX_VIEWS
from local_detour import reliable, STEP

# x/y, yaw, scale, count, error, age, point count, step flag, axis and displacement,
# local slot and its unique tag. Only the small protected index changes every step.
_ROW = struct.Struct('<4dIddH?4dB16s')
_ERRORS = (OSError, pywintypes.error, TypeError, ValueError, KeyError, OverflowError,
           struct.error, RecursionError)


def _put(path, raw, binding):
    payload = win32crypt.CryptProtectData(raw, '', binding, None, None, 1)
    if path.is_symlink() or not 0 < len(payload) < 65536:
        raise ValueError
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(payload)


def _get(path, binding):
    if path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError
    with path.open('rb') as stream:
        payload = stream.read(65536)
    if not 0 < len(payload) < 65536:
        raise ValueError
    return win32crypt.CryptUnprotectData(payload, binding, None, None, 1)[1]


class LandmarkCache:
    """One bounded cache per installed map. It cannot authorize movement or interaction."""
    def __init__(self, root, revision, client, mode):
        self.dir = Path(root).absolute() / '地标暂存'
        self.path = self.dir / 'index.bin'
        self.scope = None
        self._slots = {}
        self.written = 0
        pid, hwnd = getattr(client, 'pid', None), getattr(client, 'hwnd', None)
        if (type(pid) is int and pid > 0 and type(hwnd) is int and hwnd > 0
                and revision and revision != 'unconfigured'):
            self.scope = ['v1', revision, pid, hwnd, mode]
            self._expire()

    def _slot(self, index):
        if not 0 <= index < MAX_VIEWS:
            raise ValueError
        return self.dir / f'v{index:02}.bin'

    def _expire(self):
        # Best-effort cleanup on next use. Enforcement uses protected record ages.
        try:
            if not self.dir.is_dir() or self.dir.resolve() != self.dir:
                return
            cutoff = time.time() - MAX_AGE
            for path in [self.path] + [self._slot(i) for i in range(MAX_VIEWS)]:
                if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                    path.unlink()
        except OSError:
            pass

    def _context(self, snapshot):
        return json.dumps([self.scope, snapshot], sort_keys=True, allow_nan=False,
                          separators=(',', ':')).encode('utf8')

    def _write(self, rows):
        ids = {id(row.view) for row, age in rows}
        slots = {k: v for k, v in self._slots.items() if k in ids}
        free = set(range(MAX_VIEWS)) - {v[1] for v in slots.values()}
        out = bytearray()
        for row, age in rows:
            p = row.pose
            n, index, tag = 0, 255, bytes(16)
            if row.view is not None:
                points, desc = row.view
                n = len(points)
                key = id(row.view)
                if key not in slots:
                    index, tag = free.pop(), os.urandom(16)
                    raw = points.astype('<f4', copy=False).tobytes() + desc.tobytes()
                    self.written += _put(self._slot(index), raw, tag)
                    slots[key] = row.view, index, tag
                _, index, tag = slots[key]
            axis, dx, dy = row.step or ((0., 0.), 0., 0.)
            out.extend(_ROW.pack(p.x, p.y, p.angle, p.scale, p.count, p.error, age,
                                 n, row.step is not None, *axis, dx, dy, index, tag))
        self._slots = slots
        return bytes(out)

    def save(self, nav, p, snapshot):
        """No pixels, keypoints, account identifiers or paths in the ordinary JSON."""
        trail = nav.views
        self.written = 0
        snapshot['visual'] = False
        if not (self.scope and trail and trail.frames and trail.frames[-1].pose is p
                and trail.frames[-1].view is not None and reliable(p)):
            return False
        try:
            if self.dir.resolve() != self.dir:
                return False
            self.dir.mkdir(parents=True, exist_ok=True)
            now = trail.clock()
            rows = [(row, now-row.at) for row in trail.frames if 0 <= now-row.at < MAX_AGE]
            if not rows or rows[-1][0].pose is not p:
                return False
            snapshot['visual'] = True
            index = self._write(rows)
            self.written += _put(self.path, index, self._context(snapshot))
            return True
        except _ERRORS:
            snapshot['visual'] = False
            self._slots.clear()
            return False

    def _read(self, snapshot, now, pause):
        content = _get(self.path, self._context(snapshot))
        if not 0 < len(content) <= MAX_VIEWS * _ROW.size:
            raise ValueError
        rows, slots = [], {}
        for row in _ROW.iter_unpack(content):
            x, y, a, scale, cnt, err, age, n, walked, ux, uy, dx, dy, index, tag = row
            p = Fix(x, y, a, scale, cnt, err)
            if not (reliable(p) and 0 <= age < MAX_AGE and 0 <= x < 6144 and 0 <= y < 4096
                    and 1.30 < scale < 1.44 and (not n or 64 <= n <= 1152)):
                raise ValueError
            if age + pause >= MAX_AGE:
                continue
            step = None
            if walked:
                if not (.999 <= math.hypot(ux, uy) <= 1.001 and math.hypot(dx, dy) <= 26):
                    raise ValueError
                step = (ux, uy), dx, dy
            view = None
            if n:
                raw = _get(self._slot(index), tag)
                if len(raw) != 40*n:
                    raise ValueError
                points = np.frombuffer(raw, '<f4', n*2).reshape(n, 2)
                desc = np.frombuffer(raw, 'u1', n*32, 8*n).reshape(n, 32)
                if not ((points >= 0).all() and (points < (960, 488)).all()):
                    raise ValueError
                view = points, desc
                slots[id(view)] = view, index, tag
            rows.append(Visit(p, view, now-age-pause, step))
        if not rows or rows[-1].step is not None:
            raise ValueError
        self._slots = slots
        return rows

    def matches(self,snapshot,pose,frame):
        """Check a fresh observation against the protected last waypoint without importing a route."""
        from landmark_memory import describe
        if not (self.scope and isinstance(snapshot,dict) and snapshot.get('visual') is True and reliable(pose)):
            return False
        try:
            pause=time.time()-snapshot['stamp']
            if not 0<=pause<MAX_AGE:return False
            anchor=self._read(snapshot,time.monotonic(),pause)[-1]
            return (anchor.pose.distance(pose)<1 and abs((pose.angle-anchor.pose.angle+180)%360-180)<3
                    and same_view(describe(frame),anchor.view))
        except _ERRORS:
            return False

    def resume(self, nav, p, goal, target, snapshot, stamp):
        """Call only after a fresh stable fix. Never stitch a path across the pause."""
        trail = nav.views
        if not (self.scope and isinstance(snapshot, dict) and snapshot.get('visual') is True
                and target == snapshot.get('target') and reliable(p)
                and trail and len(trail.frames) == 1 and trail.frames[-1].pose is p):
            return 'none'
        live = trail.frames[-1]
        try:
            pause = stamp - snapshot['stamp']
            if not (0 <= pause < MAX_AGE and snapshot['goal'] == [goal.x, goal.y]
                    and math.dist(snapshot['at'], (p.x, p.y)) < STEP and live.view is not None):
                return 'none'
            rows = self._read(snapshot, trail.clock(), pause)
            if [rows[-1].pose.x, rows[-1].pose.y] != snapshot['at']:
                return 'none'
        except _ERRORS:
            return 'none'
        anchor = rows[-1]
        aligned = (anchor.pose.distance(p) < 3
                   and abs((p.angle - anchor.pose.angle + 180) % 360 - 180) < 4
                   and same_view(live.view, anchor.view))
        restored = aligned and nav.restore(snapshot, p, goal, stamp)
        trail.clear()
        trail.frames.extend(rows)
        trail.frames.append(live)
        # No step on the old anchor. Prior landmarks only influence a decision
        # after individual scene, pose, heading and excursion checks.
        return 'aligned' if restored else 'landmarks'
