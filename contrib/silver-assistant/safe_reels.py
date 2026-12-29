"""Read the PC lockbox by the illuminated frame and joined high-contrast center digits."""
import re,unicodedata
from collections import Counter
import vision
from client import np,cv2
from vision import Page,words

CENTERS=(613,853,1108,1349)
def cursor(a):
    if a.shape[0]<1024 or a.shape[1]!=1920:return
    # Gloss from one digit may light up an adjacent reel. Keep the
    # original area bound, and require a continuous full-height highlight.
    chosen=[]
    for i,x in enumerate(CENTERS):
        mask=a[458:654,x-48:x+48,1]>160
        count=int(mask.sum())
        height=int((mask.sum(axis=1)>=5).sum())
        if 1100<count<5400 and height>=172:chosen.append(i)
        elif count>150 and (height>66 or count>1500):return
    if len(chosen)==1:return chosen[0]


def controls(a):
    page=Page(words(a,(1584,891,1917,1028),1.3))
    page.guard()
    return page.any('选择密码') and page.any('切换') and page.any('AD')

def readings(a):
    if vision.engine is None:controls(a)
    imgs=[]
    for w,h in [(26,34),(24,30),(23,34),(27,33)]:
        row=np.hstack([a[562-h:562+h,x-w:x+w,0] for x in CENTERS])
        for raw in [np.clip(255.-row*3.35,0,255),np.where(row>=50,0,255)]:
            mono=cv2.copyMakeBorder(raw.astype('uint8'),6,6,10,10,cv2.BORDER_CONSTANT,value=255)
            imgs.append(cv2.cvtColor(mono,cv2.COLOR_GRAY2BGR))
    return [(unicodedata.normalize('NFKC',s),round(float(p),3)) for s,p in vision.engine.text_recognizer(imgs)[0]]

def inspect(a):
    k=cursor(a)
    if k is None or not controls(a):return
    results=readings(a)
    votes=Counter(s for s,p in results if re.fullmatch('[0-9]{4}',s) and p>=.55)
    if len(votes)!=1:return
    s,n=votes.most_common(1)[0]
    if n>=3 and max(p for t,p in results if t==s)>.7:return s,k


def reward(a,scale=1.25):
    # Only the receipt directly after the last wheel, with matching edge items.
    from client import ROOT
    if a.shape[1]!=1920 or a.shape[0]<900 or cursor(a) is not None:return
    p=Page(words(a,(560,535,1360,894),scale))
    p.guard()
    if p.any('预览','可能获得','消耗','是否','确认','兑换'):return
    if not p.find('已获得',region=(933,590,987,615),minimum=.69):return
    result={}
    with np.load(ROOT/'chest_key.npz',allow_pickle=False) as refs:
        for name,key,left,x in [('晶体','gem',604,696),('盎司','coin',1199,1279)]:
            rect=a[628:741,left:left+116]
            scores=[cv2.matchTemplate(rect,cv2.resize(refs[key],None,fx=k,fy=k),
                         cv2.TM_CCOEFF_NORMED).max() for k in (2.32,2.36,2.40,2.44)]
            if max(scores)<.76:return
            labels=[w.s for w in p.items if abs(w.x-x)<16 and abs(w.y-721)<10]
            if len(labels)!=1 or not re.fullmatch('[1-9][0-9]{0,5}',labels[0]):return
            result[name]=int(labels[0])
    return result
