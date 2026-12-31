"""Straight jump corridors. Inputs are map cells, profile distances are centimetres.

No input primitives. The local profiles restrict the search to motion tubes
also checked against sub-grid mesh hulls. They are not player measurements.
"""
import math
import cv2
import numpy as np


PEAKS=(145,155,165)
PROFILES=(((18,-11),625,10),((18,-12),575,5))
RUN=60*math.sqrt(2)
BRAKE=60
ANGLE=1.5
SPAN_ERROR=25


def margin(start,span,error,altitude,high,peak=PEAKS[0]):
    # The earliest possible contact is the fastest approach. Latest departure
    # is at the smallest velocity component normal to the fixed diagonal rail.
    normal=math.sqrt(2)
    a=20*sum(start)
    before=(a+77-normal*(52+error))/(normal*(span+SPAN_ERROR))
    after=(a+103+normal*(52+error))/(normal*(span-SPAN_ERROR)*math.cos(math.radians(ANGLE)))
    if not 0<=before<=after<=1:return -math.inf
    return min(altitude(t,peak) for t in (before,after))-high-99


def band(grid,start,lo,hi,error):
    # Enclose the entire rectangle, including the half-diagonal of each pixel.
    a,b=np.moveaxis(grid-start,-1,0)
    u=-(a+b)*math.sqrt(200)
    v=(a-b)*math.sqrt(200)
    pad=math.sqrt(200)+error
    theta=math.radians(ANGLE)
    return ((u>=min(lo,lo*math.cos(theta))-pad)&(u<=max(hi,hi*math.cos(theta))+pad)
            &(abs(v)<=pad+max(abs(hi),abs(lo))*math.sin(theta)))


def contains(grid,site,walk,start,span,error,drop,altitude,high,low):
    edge=margin(start,span,error,altitude,high)
    if edge<10:return
    run=band(grid,start,-RUN,0,error)
    touch=band(grid,start,span-SPAN_ERROR,span+SPAN_ERROR+BRAKE,error)
    swept=band(grid,start,-RUN,span+SPAN_ERROR+BRAKE,error+52)
    if np.any(run&~site.upper) or np.any(swept&~site.open):return
    flat=walk&(site.h==0)
    if np.any(touch&~flat) or not touch.any():return
    # Four-connected flat support all the way from any possible rest cell.
    if cv2.connectedComponents(touch.astype('uint8'),connectivity=4)[0]!=2:return
    # When the lowest possible foot plane reaches the dropped object, keep
    # the forward projection past it even on the shortest, slowest profile.
    peak=PEAKS[0]
    t=(math.sqrt(peak)+math.sqrt(peak+high-low-124))/(math.sqrt(peak)+math.sqrt(peak+high-low))
    gap=t*(span-SPAN_ERROR)*math.cos(math.radians(ANGLE))-error
    gap-=(sum(start)-sum(drop))*math.sqrt(200)
    if gap<42+57+10+math.sqrt(200):return
    return dict(key='WD',facing=-90,heading=-45,heading_error_deg=ANGLE,position_error_cm=error,
                range_cm=[span-SPAN_ERROR,span+SPAN_ERROR],peak_cm=[min(PEAKS),max(PEAKS)],
                brake_max_cm=BRAKE,runup_cm=round(RUN,2),rest_cells=int(touch.sum()),
                rail_margin_cm=round(float(edge),1),calibrated=False,executable=False)


def rejoin(grid,profile,start,landing,approach):
    """One successor per supported rest cell until it joins the approach."""
    from collections import deque
    lo,hi=profile['range_cm']
    mask=band(grid,start,lo,hi+BRAKE,profile['position_error_cm'])
    stops={tuple(map(int,p)) for p in grid[mask]}
    # A path from the nominal landing already exists. Prefer its later points
    # when multiple exits have the same cost.
    roots=[tuple(p) for p in reversed(approach) if tuple(p) in stops]
    if tuple(landing) not in stops or not roots:return
    seen=set(roots)
    queue=deque(roots)
    result=[]
    while queue:
        x,y=queue.popleft()
        for p in ((x+1,y),(x,y+1),(x-1,y),(x,y-1)):
            if p not in stops or p in seen:continue
            result.append((p,(x,y)))
            seen.add(p)
            queue.append(p)
    if seen==stops:return result
