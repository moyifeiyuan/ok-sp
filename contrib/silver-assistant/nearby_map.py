"""An in-memory neighbourhood map from consecutive game minimaps. No world coordinates."""
import cv2
import numpy as np

from client import Stop

_C = np.array([92., 92.5])
_y, _x = np.mgrid[:185, :185]
_r = np.hypot(_x - _C[0], _y - _C[1])
_RING = np.uint8((_r > 15) & (_r < 74))*255


def _features(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[0] < 235 or frame.shape[1:] != (1920, 3)):
        raise Stop('小地图尺寸不符')
    tile = frame[50:235, 98:283].copy()
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    points, desc = cv2.SIFT_create(contrastThreshold=.018).detectAndCompute(gray, _RING)
    if desc is None or len(points) < 16:
        raise Stop('小地图地形特征不足，暂不更新')
    return tile, np.float32([k.pt for k in points]), desc


def _fit(ref, sample):
    matches = cv2.BFMatcher().knnMatch(sample[2], ref[2], k=2)
    best = {}
    for a, b in matches:
        if a.distance < .74*b.distance and (a.trainIdx not in best or a.distance < best[a.trainIdx].distance):
            best[a.trainIdx] = a
    if len(best) < 12:
        return None
    x = np.float32([sample[1][a.queryIdx] for a in best.values()]) - _C
    y = np.float32([ref[1][a.trainIdx] for a in best.values()]) - _C
    m, keep = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=1.65)
    if m is None or keep is None or keep.sum() < max(12, len(best)*.58):
        return None
    scale = np.linalg.norm(m[:, 0])
    if not .977 < scale < 1.023 or np.linalg.norm(m[:, 2]) > 26:
        return None
    hull = x[keep.ravel()>0].astype(np.float32)
    if cv2.contourArea(cv2.convexHull(hull)) < 1900:
        return None
    # Never compound fitted scale changes between stationary observations.
    m[:, :2] /= scale
    return np.vstack((m, [0., 0., 1.]))


class NearbyMap:
    """Short relative track. No prediction after a missed match or between sessions."""
    def __init__(self):
        self.tiles = []
        self.track = []
        self.current = None
        self.owner = None

    def add(self, frame):
        sample = _features(frame)
        if self.current is None:
            transform = np.eye(3)
        else:
            inc = _fit(self.current[0], sample)
            if inc is None:
                raise Stop('小地图缺少重合地形，已保留上一张附近图')
            transform = self.current[1] @ inc
            # Re-anchor to an earlier overlapping observation to limit drift.
            for ref, pose in self.tiles[-14:]:
                if np.linalg.norm(pose[:2, 2]-transform[:2, 2]) > 18:
                    continue
                link = _fit(ref, sample)
                if link is None:
                    continue
                alt = pose @ link
                if (np.linalg.norm(alt[:2, 2]-transform[:2, 2]) < 2.
                        and np.linalg.norm(alt[:2, :2]-transform[:2, :2]) < .07):
                    transform = alt
                    break
        self.current = (sample, transform)
        xy = transform[:2, 2]
        if not self.tiles or np.linalg.norm(xy-self.tiles[-1][1][:2, 2]) >= 3:
            self.tiles.append(self.current)
            self.tiles = self.tiles[-64:]
        if not self.track or np.linalg.norm(xy-self.track[-1]) > .8:
            self.track.append(xy.copy())
            self.track = self.track[-256:]
        return xy.copy()

    def render(self):
        if self.current is None:
            raise Stop('还没有附近地图')
        # The image stays in the UI. Never register it as an absolute map layer.
        center = self.current[1][:2, 2]
        origin = np.array([150, 135]) - center
        pic = np.full((270, 300, 3), (58, 43, 27), np.uint8)
        for (tile, _, _), pose in [*self.tiles, self.current]:
            shift = pose[:2, 2] + origin
            if np.any(shift < -80) or np.any(shift > (380, 350)):
                continue
            affine = pose[:2].copy()
            affine[:, 2] = shift - affine[:, :2] @ _C
            mask = cv2.warpAffine(_RING, affine, (300, 270), flags=cv2.INTER_NEAREST)
            patch = cv2.warpAffine(tile, affine, (300, 270))
            cv2.copyTo(patch, mask, pic)
        line = np.int32(np.rint(np.array(self.track)+origin))
        if len(line) > 1:
            cv2.polylines(pic, [line], False, (148, 226, 46), 2, cv2.LINE_AA)
        cv2.circle(pic, (150,135), 5, (66, 199, 255), -1, cv2.LINE_AA)
        arrow = np.int32(np.rint([150,135] - self.current[1][:2, 1]*13))
        cv2.arrowedLine(pic, (150,135), tuple(arrow), (235,245,255), 2, cv2.LINE_AA, tipLength=.4)
        return pic


def read_nearby(c, prior=None):
    """Read a consistent two-frame patch. Never send keys, open menus or write to disk."""
    from oksp_signals import nearby, describe
    from vision import exploring
    a = c.grab()
    c.sleep(.18)
    b = c.grab()
    if not exploring(a) or not exploring(b):
        raise Stop('请停在有小地图的地面探索页面')
    owner = c.pid, c.hwnd
    view = NearbyMap()
    view.owner = owner
    view.add(a)
    if np.linalg.norm(view.add(b)) > 3:
        raise Stop('两次小地图定位差异过大，暂不更新')
    if prior is not None and owner == prior.owner:
        try:
            prior.add(b)
            view = prior
        except Stop:
            pass   # start a separate map, never draw a connecting segment
    return view, describe(nearby(a, b))
