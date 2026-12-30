"""Advisory OK-SP sidebar check. A match never supplies or replaces a receipt."""
from types import SimpleNamespace
import math

import cv2
import numpy as np

import oksp_chest as reader
import oksp_models as models
from vision import ocr_engine

# Long item names scroll. Only compare the short, fixed labels used by toast().
SHORT = {'反应釜晶体': '晶体', '反应金晶体': '晶体', '盎司': '盎司', '益司': '盎司', '声望': '声望'}


def padded_mean(engine):
    """Some bundled PP-OCR decoders average n scores with an extra zero.
    Probe known scores first. Conversion is valid only for one symbol per token.
    """
    decoder = getattr(getattr(engine, 'text_recognizer', None), 'postprocess_op', None)
    vocabulary = getattr(decoder, 'character', None)
    if (not isinstance(vocabulary, (tuple, list)) or len(vocabulary) < 3
            or any(len(s) != 1 for s in vocabulary[1:]) or not callable(getattr(decoder, 'decode', None))):
        return False
    try:
        pairs = decoder.decode(np.array([[1, 2], [1, 0]]), np.array([[.9, .9], [.9, .9]]))
        return (len(pairs[0][0]) == 2 and len(pairs[1][0]) == 1
                and math.isclose(pairs[0][1], .6) and math.isclose(pairs[1][1], .45))
    except (AttributeError, TypeError, ValueError, IndexError):
        return False


class LocalOCR:
    def __init__(self):
        self.engine = None
        self.backend = None

    def ocr(self, *, frame, threshold, log, screenshot):
        if self.engine is None:
            self.engine = models.optional()
            self.backend = models.V6 if self.engine is not None else models.DEFAULT
            if self.engine is None:
                self.engine = ocr_engine()
            self.padded = padded_mean(self.engine)
        scale = 1.5
        img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        old = getattr(self.engine, 'text_score', None)
        try:
            raw, _ = self.engine(img, use_cls=False, text_score=threshold)
        finally:
            if old is not None:
                self.engine.text_score = old
        found = []
        for box, name, confidence in raw or ():
            coords = np.asarray(box, dtype=float) / scale
            prob = float(confidence)
            if not name or coords.shape != (4, 2) or not np.isfinite(coords).all() or not 0 <= prob <= 1:
                return None
            if self.padded:
                prob *= (len(name)+1)/len(name)
                if prob > 1.00001:
                    return None
            x, y = coords.min(axis=0)
            w, h = coords.max(axis=0)-(x, y)
            if w <= 0 or h <= 0:
                return None
            found.append(SimpleNamespace(name=name, confidence=min(prob, 1.), x=x, y=y, width=w, height=h))
        return found


def cross_check(frames, rows, cancel=None):
    """Compare all readable counts, including late contradictions. Never join two frames."""
    task = LocalOCR()
    observed = {}
    verified = {}
    conflict = False
    shown = 0
    for frame, primary in zip(frames, rows, strict=True):
        if cancel is not None and cancel.is_set():
            from client import Stop
            raise Stop('任务已取消')
        for key in set(SHORT.values()) & primary.keys():
            observed.setdefault(key, set()).add(primary[key])
        reading = reader.read_items(frame, task)
        if reading.kind != reader.SHOWN:
            continue
        shown += 1
        current = {}
        for label, value in reading.rows:
            key = SHORT.get(label)
            if key is None:
                continue
            if key in current:
                conflict = True
            current[key] = value
            observed.setdefault(key, set()).add(value)
            if primary.get(key) == value:
                verified[key] = verified.get(key, 0)+1
    conflict |= any(len(values) > 1 for values in observed.values())
    return dict(backend=task.backend, shown_frames=shown, matching_frames=verified, conflict=conflict)
