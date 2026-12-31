"""Local four-digit chalk recognition on normalised game frames."""
import re

import cv2
import numpy as np
import vision


def _rows(blur, kernel):
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    strokes = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, element)
    _, _, stats, _ = cv2.connectedComponentsWithStats((strokes > 13).astype(np.uint8))
    chars = sorted((int(x), int(y), int(w), int(h), int(n))
                   for x, y, w, h, n in stats
                   if 38 < h < 166 and 4 < w < 168 and n > 80
                   and x > 270 and x+w < 1900 and 175 < y < 810)
    for first in chars:
        x, y, w, h, _ = first
        if w > h:
            continue
        band = [r for r in chars
                if x-1.8*h <= r[0] <= x+5.45*h and abs(r[1]+r[3]/2-y-h/2) < h*.48
                and .58*h <= r[3] <= h*1.55 and .035 < r[4]/(r[2]*r[3]) < .58
                and r[2] < r[3]*1.4]
        near = [r for r in band if x <= r[0] <= x+3.65*h]
        if len(near) != 4 or near[0] != first:
            continue
        gaps = np.diff([r[0]+r[2]/2 for r in near])
        # 避免把较长的一行截成前四位或后四位。
        left, right = (r[0]+r[2]/2 for r in (near[0], near[-1]))
        if any(.38*h <= max(left-(r[0]+r[2]/2), r[0]+r[2]/2-right) <= min(1.55*h, 1.9*gaps.min())
               for r in band if r not in near):
            continue
        if gaps.min() < .38*h or gaps.max() > min(1.55*h, 1.9*gaps.min()):
            continue
        if any(p[0]+p[2] > q[0]+.06*h for p, q in zip(near, near[1:])):
            continue
        top = min(r[1] for r in near)
        right = max(r[0]+r[2] for r in near)
        bottom = max(r[1]+r[3] for r in near)
        if 1.7 < (right-x)/(bottom-top) < 4:
            yield x, top, right, bottom


def _read_crop(gray):
    views = []
    for kernel in (13, 23):
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        roi = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, shape)
        for scale in (2, 4, 7):
            ink = 255-cv2.convertScaleAbs(roi, alpha=scale)
            ink = cv2.copyMakeBorder(ink, 5, 5, 8, 8, cv2.BORDER_CONSTANT, value=255)
            views.append(cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR))
    reads = vision.ocr_engine().text_recognizer(views)[0]
    return [(v, float(p)) for v, p in reads]


def overlap(first, second):
    l, t, r, b = first
    x, y, u, v = second
    shared = max(0, min(r, u)-max(l, x))*max(0, min(b, v)-max(t, y))
    total = (r-l)*(b-t)+(u-x)*(v-y)-shared
    return shared/total if total > 0 else 0


def examine(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.shape[1:] != (1920, 3) or not 1010 <= len(frame) <= 1080):
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    # Merge proposals for the same row, never count the two scales as two frames.
    rows = list(_rows(blur, 17))
    for rect in _rows(blur, 25):
        if not any(overlap(rect, prior) > .82 for prior in rows):
            rows.append(rect)
    if len(rows) != 1:
        return []
    x, y, r, b = rows[0]
    pad = int((b-y)*.1)
    if x-pad <= 0 or r+pad >= gray.shape[1] or b+pad >= len(gray):
        return []
    return [(rows[0], _read_crop(gray[y-pad:b+pad, x-pad:r+pad]))]


def candidate(readings):
    if len(readings) != 1:
        return None
    rect, reads = readings[0]
    if len(reads) != 6:
        return None
    digits = reads[0][0]
    if not isinstance(digits, str) or not re.fullmatch('[0-9]{4}', digits):
        return None
    if not all(s == digits and .60 <= p <= 1 for s, p in reads):
        return None
    average = sum(p for _, p in reads)/len(reads)
    if average >= .70:
        return dict(digits=digits, rect=rect, score=round(average, 3))


def repeated(last, current):
    if not (last and current) or last['digits'] != current['digits']:
        return False
    if last['image'] == current['image'] or not .10 <= current['time']-last['time'] <= 4:
        return False
    return overlap(last['rect'], current['rect']) >= .75
