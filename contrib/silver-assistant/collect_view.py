"""Record an observed field prompt, never award progress from a prompt."""
import math
import numpy as np

import atlas_store as store
import oksp_chest
from oksp_receipt import LocalOCR

# A generic search, investigation or material is not a map chest.
LABELS = {'翻找','调查','红茶','保险箱','开启宝箱','遗失包裹','拾取遗失包裹','邮筒','文件与笔记','证据','图片'}


def inspect_pair(first, second):
    if any(not isinstance(a,np.ndarray) or a.shape!=(1080,1920,3) or a.dtype!=np.uint8
           for a in (first,second)) or np.array_equal(first[:1000],second[:1000]):
        return None
    task = LocalOCR()
    def read(frame):
        q = oksp_chest.read_prompt(frame, task)
        if q.kind in (oksp_chest.OTHER, oksp_chest.OPEN) and q.key=='F' and q.text in LABELS:
            return q.text
    value = read(first)
    if value and read(second)==value:
        return value


def report(at, fix, cue, label):
    if not label or fix.count<14 or fix.error>=.83 or not math.isfinite(fix.error):
        return None
    # Only report map proximity. No association, identification or click authority follows from distance.
    nearest = sorted((round(fix.distance(m),2), m.id) for m in at.db.values()
                     if m.floor=='surface' and store.included(m) and fix.distance(m)<=14)
    return dict(prompt=label, key='F', ring=cue['color'], nearby_ids=[k for _,k in nearest[:4]],
                interacted=False, collected=False)
