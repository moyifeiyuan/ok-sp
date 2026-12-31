"""Versioned hints for high entrances. Endpoints never grant movement, height or interaction."""
from functools import lru_cache
from hashlib import sha256
import json
from math import hypot
import atlas_store as st

_DIGEST='27081fb76275d0050b006b324208ee93ea3d345956f1639fc6ac723728fa622a'
_NAME='special-approach-v1.json'


@lru_cache(maxsize=2)
def _load(path,rev,stamp,digest):
    if not path.is_file() or path.resolve()!=path or not 0<stamp[0]<=128*1024:return ()
    with path.open('rb') as fp:raw=fp.read(128*1024+1)
    if sha256(raw).hexdigest()!=digest:return ()
    data=json.loads(raw)
    if data['revision']!=rev or data['version']!=1:return ()
    return tuple(data['links'].items())


def index():
    try:
        path=st.BASE/_NAME
        s=path.stat()
        return _load(path,st.REV,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),_DIGEST)
    except (OSError,RuntimeError,ValueError,KeyError,TypeError):
        return ()


def candidates(m,*,pose=None):
    """Only rank explicit endpoints. Do not snap a street to a roof or create a chain."""
    if (not m.walkable or m.floor!='surface' or
            (m.item not in ('explore_grid','explore_doorlock') and
             (m.item not in st.SIMPLE or m.access not in ('upper','roof')))):
        return []
    out={}
    for key,row in index():
        start,end=row['source'],row['target']
        lift=row['kind']=='ascent'
        source_gap=hypot(m.x-start[0],m.y-start[1])
        target_gap=hypot(m.x-end[0],m.y-end[1])
        if lift:
            if source_gap>55 or target_gap>55:continue
            if m.z is not None and abs(start[2]-m.z)>250:continue
            gap=max(source_gap,target_gap)
            point=start
        else:
            gap=min(source_gap,target_gap)
            if gap>36:continue
            point=start if source_gap<target_gap else end
            if m.z is not None and point[2]<m.z+180:continue
        item=dict(setup=key,kind=row['kind'],source=list(start),target=list(end),
                  near=list(point),distance_px=round(gap,2),trigger_px=row['trigger'],
                  verified=False,connected=False)
        if pose is not None:
            d=hypot(pose.x-point[0],pose.y-point[1])
            item['from_pose_px']=round(d,2)
            item['within_trigger_xy']=d<=row['trigger'] if lift else None
        out.setdefault(row['kind'],[]).append(item)
    return [item for key in ('ascent','rail') for item in sorted(out.get(key,()),
            key=lambda r:(r['distance_px'],r['setup']))[:2]]


_STREET='1d8b9d51b34fdc935273ef044a4e7c528c5af7188e292904f704b61c2842414e'


def street_review(m,pose,*,closed,gate_digest,instance):
    """Veto nearby but separated lift suggestions only at measured closed-gate viewpoints."""
    entries=candidates(m,pose=pose)
    if closed is not True or not entries:return entries
    path=st.BASE/'street-review-v1.json'
    try:
        if not path.is_file() or path.resolve()!=path or path.stat().st_size>4096:return entries
        with path.open('rb') as fp:raw=fp.read(4097)
        if sha256(raw).hexdigest()!=_STREET:return entries
        review=json.loads(raw)
        if review['revision']!=st.REV or review['moves']!=_DIGEST or review['gates']!=gate_digest:return entries
        for s in review['entries']:
            if s['instance']!=instance or not any(hypot(x-pose.x,y-pose.y)<.75 for x,y in s['origins']):continue
            for item in entries:
                if (item['setup']==s['setup'] and item['kind']=='ascent'
                        and s['plane_gap_min']>item['trigger_px'] and not item['within_trigger_xy']):
                    item['defer']='关门时同高度路径受阻，先核对其他入口'
                    item['geometry_checks']=s['checks']
        return entries
    except (OSError,RuntimeError,ValueError,KeyError,TypeError):
        return entries


_RAIL='df40e6f124ddb824c204fce177e97fd796b9de0d0c536b40a006e91d4cb5a63b'


def rail_views(entries,pose,*,gate_digest,instance):
    """Modelled lines of sight for inspection only, with no controller input or exit plan."""
    path=st.BASE/'rail-view-v1.json'
    try:
        if not path.is_file() or path.resolve()!=path or path.stat().st_size>4096:return []
        with path.open('rb') as fp:raw=fp.read(4097)
        if sha256(raw).hexdigest()!=_RAIL:return []
        row=json.loads(raw)
        if (row['revision']!=st.REV or row['instance']!=instance or row['gates']!=gate_digest
                or row['moves']!=_DIGEST or not any(e['kind']=='rail' and e['setup']==row['setup'] for e in entries)):return []
        out=[]
        for name,v in row['views'].items():
            gap=hypot(pose.x-v['origin'][0],pose.y-v['origin'][1])
            if gap>18:continue
            out.append(dict(setup=row['setup'],source=name,origin=v['origin'],map_gap=round(gap,2),
                            target=v['target'],bearing=v['bearing'],elevation=v['elevation'],
                            verified=False,interact=False))
        return out
    except (OSError,RuntimeError,ValueError,KeyError,TypeError):
        return []
