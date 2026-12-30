"""Read OK-SP minimap cues from the same normalised WGC frames as navigation."""
from dataclasses import asdict
import math

import numpy as np

from client import Stop
from oksp_ring import read_ring, RED, GOLD, PLAIN, BESIDE, NEAR
from vision import exploring


def angle_gap(a, b):
    return abs((a-b+180) % 360-180)


def sample(frame):
    if (not isinstance(frame, np.ndarray) or frame.shape != (1080, 1920, 3)
            or frame.dtype != np.uint8 or not exploring(frame)):
        return None
    return read_ring(frame)


def agree(a, b):
    if a is None or b is None or (a.color, a.reach) != (b.color, b.reach):
        return False
    if a.color == PLAIN or a.reach == BESIDE:
        return a.angle is None and b.angle is None
    return (a.angle is not None and b.angle is not None
            and math.isfinite(a.angle) and math.isfinite(b.angle)
            and angle_gap(a.angle, b.angle) <= 14)


def nearby(a, b):
    first, last = sample(a), sample(b)
    if not agree(first, last):
        return dict(color='unknown', reach=None, angle=None)
    return asdict(last)


def describe(cue):
    color = cue['color']
    if color not in (GOLD, RED):
        return '未见彩色提示' if color == PLAIN else '附近提示未核实'
    label = '红圈·可疑目标' if color == RED else '金圈·附近物品'
    if cue['reach'] == BESIDE:
        return label+' 身旁'
    side = '近处' if cue['reach'] == NEAR else '远处'
    return f"{label} {side} {cue['angle']:+.0f}°"


def hunt_ring(c, attempts):
    """Keep the local pixel counts for pace. Require two fresh, compatible bearings."""
    prior = None
    uncertain = False
    for index in range(max(2, attempts)):
        if index:
            c.hold(.12)
        frame = c.grab()
        cue = sample(frame)
        if cue is None:
            uncertain = True
            prior = None
            continue
        local = c.direction(frame)
        if cue.color != RED or not local:
            uncertain |= bool(local) or cue.color == RED
            prior = None
            continue
        uncertain = True
        area, angle, tip = local
        if cue.reach == BESIDE:
            if area:
                prior = None
                continue
        elif area and angle_gap(angle, cue.angle) > 22:
            raise Stop('两种小地图读法的寻怪方向冲突')
        if prior and agree(prior[0], cue):
            if cue.reach == BESIDE:
                return (0, 0, 0)
            # A cropped tip may disappear for a frame. At least one of the
            # local observations must corroborate the OK-SP heading.
            support = local if area >= 44 else prior[1]
            if support[0] >= 44 and angle_gap(support[1], cue.angle) <= 22:
                return (support[0], cue.angle, support[2])
        prior = cue, local
    if uncertain:
        raise Stop('未连续核实红圈和目标方向，已暂停追踪')
    return None
