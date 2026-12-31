"""Bounded actions for the background worker."""
from client import Stop
from vision import Page,words,exploring,combat_hud,hp_bar
from daily_survey import checked,points,red_tiers
from growth import ensure

def daily(c,collect=False):
    a,p=c.open_list()
    p.guard()
    count=points(p)
    if count is None:count=points(Page(words(a,(235,288,462,858),1.75)))
    ensure(count is not None,'无法验证足迹数值，未领取')
    gifts=red_tiers(a)
    current=f'足迹 {count}/100，亮起档位 {gifts}'
    if not collect or (count>=100 and not gifts):return current+'，未领取'
    c.log(current)
    return c.claim_available()

def pale_bar(a):
    # White enemy health over the darker second gauge in street encounters.
    import cv2
    import numpy as np
    if not isinstance(a,np.ndarray) or a.shape!=(1080,1920,3):return False
    sub=a[120:780,134:1800]
    blue,green,red=cv2.split(sub)
    low=cv2.min(cv2.min(blue,green),red)
    high=cv2.max(cv2.max(blue,green),red)
    mask=((low>=171)&((high-low)<36)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,36),np.uint8))
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if not (5<=h<=13 and max(42,h*7)<=w<=240 and 4<y<len(low)-32):continue
        if cv2.contourArea(c)<.68*w*h:continue
        light=low[y:y+h,x+2:x+w-3]
        below=high[y+h+2:y+h+14,x+2:x+w-3]
        if np.median(light)>203 and (np.median(below,axis=1)<79).sum()>=2:return True
    return False


def street_encounter(a):
    return pale_bar(a) and street_counter(a) is not None


def street_counter(a):
    import re
    status=''.join(w.s for w in words(a,(0,230,455,334),1.45)).replace(' ','')
    match=re.search(r'击败所有敌人[：:（(]*([0-4])/5(?!\d)',status)
    if not match:return
    hud=Page(words(a,(1450,390,1917,1020),1.45))
    if (hud.any('化解','闪避') and hud.any('简化模式','锁定')
            and not hud.any('确认','购买','使用道具','支付','进入历练','消耗','领奖','继续','领取','选项','点击','复活')):return int(match[1])


def street_rounds(c,steps):
    # Camera cuts can hide the bar. Require the remaining enemy counter
    # and combat controls again after each cut, before every new attack.
    from ash_flow import attack
    last=-1
    for n in range(steps):
        for _ in range(8):
            a=c.grab()
            if exploring(a):return '恢复探索界面，停止攻击'
            count=street_counter(a)
            if count is not None:break
            c.hold(.24)
        if count is None or count<last:return '街头战斗目标变化，已停止'
        last=count
        c.log(f'街头遭遇战 {count}/5，攻击轮次 {n+1}')
        attack(c,n)
    return '街头战斗达到动作上限，已停止'


def fight(c,steps=24):
    def active(a):
        return not exploring(a) and ((hp_bar(a) and combat_hud(a)) or street_encounter(a))
    consecutive=0
    for _ in range(6):
        a=c.grab()
        if exploring(a):break
        consecutive=consecutive+1 if active(a) else 0
        if consecutive==2:break
        if not consecutive:c.hold(.12)
    if consecutive!=2:raise Stop('未读到稳定的战斗界面和敌方血条')
    if street_encounter(a):return street_rounds(c,steps)
    for i in range(steps):
        if not active(c.grab()):return '已停止输出，血条或战斗界面变化。未判定胜负'
        if i%4==0:c.tap('Q',.065)
        if i%3==0:c.tap('E',.075)
        if not active(c.grab()):return '已停止输出，战斗画面发生变化'
        c.button('L',True)
        try:c.hold(.54)
        finally:c.button('L',False)
        c.hold(.15)
    return '达到单次战斗动作上限，未继续追击'
