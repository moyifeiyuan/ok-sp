"""Time-limited local walk sampling. Never sends input or saves a desktop frame."""
import math
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

import atlas_store as st

KEYS=('D','SD','S','SA','A','WA','W','WD')
SIZE=(128,72)


def folder():
    return st.WORLD/'寻路训练'/'实景'


def enabled():
    path=folder()/'sample-until.txt'
    try:
        if not path.is_file() or path.resolve()!=path or path.stat().st_size>32:return False
        return 0<float(path.read_text('ascii'))-time.time()<=3600
    except (OSError,ValueError):return False


def mask(scene):
    # Keep these margins neutral in both historic and new samples.
    scene[:27,:24]=110
    scene[-20:,:22]=110
    scene[:,-9:]=110
    return scene


def crop(a):
    if a.dtype!=np.uint8 or len(a.shape)!=3 or a.shape[1:]!=(1920,3) or a.shape[0]<969:
        raise ValueError('需要已校准的探索画面')
    # Keep the central play area. Exclude minimap, quest log, portraits,
    # action buttons, chat, item strip and the lower account bar.
    return mask(cv2.resize(a[159:969,255:1695],SIZE,interpolation=cv2.INTER_AREA))


def before(c,f,key,seconds,action):
    if action=='短跳' or key not in KEYS or not .24<=seconds<=1.2 or not enabled():return None
    from ash_flow import locator
    from vision import exploring
    from client import Stop
    a=c.grab()
    if not exploring(a):raise Stop('采样前探索画面已变化，停止走位')
    try:
        fix=locator().fix(a)
    except Stop:return None
    if (fix.count<14 or fix.error>.84 or fix.distance(f)>2.2 or
            abs((fix.angle-f.angle+180)%360-180)>4):return None
    return crop(a),fix,key,seconds,time.monotonic()


def finish(sample,now):
    if sample is None:return
    patch,f,key,seconds,start=sample
    if (not enabled() or time.monotonic()-start>seconds+2.5 or now.count<14
            or now.error>.84 or f.distance(now)>seconds*30+5):return
    root=folder()
    try:
        if len(list(root.glob('step-*.npz')))>=2400:return
        t=math.radians(f.angle)+KEYS.index(key)*math.pi/4
        data=np.array([f.x,f.y,f.angle,now.x,now.y,now.angle,KEYS.index(key),seconds,
                       f.count,f.error,now.count,now.error,math.cos(t),math.sin(t)],np.float64)
        if not np.isfinite(data).all():return
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as out:
            temp=Path(out.name)
            try:np.savez_compressed(out,scene=patch,move=data,rev=st.REV)
            except OSError:
                out.close()
                temp.unlink(missing_ok=True)
                return
        try:os.replace(temp,root/('step-'+str(time.time_ns())+'.npz'))
        finally:temp.unlink(missing_ok=True)
    except OSError:
        return


def start(minutes):
    if type(minutes)!=int or not 1<=minutes<=60:raise ValueError('采样时间应为 1 至 60 分钟')
    if st.REV=='unconfigured':raise ValueError('请先导入本机地图')
    root=folder()
    if root.resolve()!=root:raise ValueError('采样位置不符')
    root.mkdir(parents=True,exist_ok=True)
    path=root/'sample-until.txt'
    if path.resolve()!=path:raise ValueError('采样配置异常')
    path.write_text(str(time.time()+60*minutes),'ascii')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='仅本机采集短时走位样本，传 0 停止')
    parser.add_argument('minutes',type=int)
    value=parser.parse_args().minutes
    if value==0:(folder()/'sample-until.txt').unlink(missing_ok=True)
    else:start(value)
