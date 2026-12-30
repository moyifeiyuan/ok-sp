"""Prepare movement labels and camera-aligned map crops for offline evaluation."""
import hashlib
import math

import cv2
import numpy as np
import nav_observe as observe
import atlas_store as store


def label(move):
    if (move.shape!=(14,) or move.dtype!=np.float64 or not np.isfinite(move).all() or
            not 0<=move[6]<=7 or int(move[6])!=move[6]):return None
    x,y,angle,u,v,heading,idx,dt,n1,e1,n2,e2,c,s=move
    if not (0<=x<6144 and 0<=u<6144 and 0<=y<4096 and 0<=v<4096):return None
    if min(n1,n2)<14 or max(e1,e2)>.85 or min(e1,e2)<0:return None
    a=math.radians(angle)+idx*math.pi/4
    if abs(math.cos(a)-c)+abs(math.sin(a)-s)>1e-4:return None
    if dt!=0 and not .30<=dt<=1.2:return None
    dx,dy=u-x,v-y
    dist=math.hypot(dx,dy)
    if dist<1.05:return 1
    ahead=dx*c+dy*s
    if ahead<max(3,dt*6) or dist>max(18,dt*24) or ahead<.80*dist:return None
    if dt==0 and dist<4:return None
    return 0


def ground(image,move):
    # The map crop uses the pre-step pose and chosen direction only.
    x,y=move[:2]
    c,s=move[-2:]
    matrix=np.float32([[-s,-c,x+16*s+22*c],[c,-s,y-16*c+22*s]])
    return cv2.warpAffine(image,matrix,(32,32),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def samples():
    folder=observe.folder()
    base=store.BASE/'assets/map.png'
    if not base.is_file():raise ValueError('未找到本机底图')
    image=cv2.imdecode(np.fromfile(base,np.uint8),1)
    if image is None or image.shape!=(4096,6144,3):raise ValueError('底图版本或尺寸不符')
    seen=set()
    for root in (folder,folder/'reference'):
        for p in sorted(root.glob('step-*.npz'))[:2400]:
            if p.resolve()!=p or p.stat().st_size>60000:continue
            with np.load(p,allow_pickle=False) as z:
                if str(z['rev'])!=store.REV:continue
                scene,move=z['scene'],z['move']
            y=label(move)
            if y is None or scene.dtype!=np.uint8 or scene.shape!=(72,128,3):continue
            if move[7]==0 and root==folder:continue
            scene=observe.mask(scene)
            # An exact duplicate with the same movement key counts just once.
            signature=hashlib.sha256(scene.tobytes()+bytes([int(move[6])])).digest()
            if signature in seen:continue
            seen.add(signature)
            yield dict(scene=scene,chip=ground(image,move),direction=int(move[6]),x=float(move[0]),
                       y=float(move[1]),label=y,source='archive' if root!=folder else 'live')


def split(records,cut,margin=64):
    west=[s for s in records if s['x']<=cut-margin]
    east=[s for s in records if s['x']>=cut+margin]
    return west,east
