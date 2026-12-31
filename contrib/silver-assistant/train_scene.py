"""Optional CPU experiment. Fitted weights are local only, with no game input path."""
import argparse
from collections import Counter
import math

import cv2
import numpy as np
import torch
from torch import nn

import atlas_store as store
import nav_observe
from scene_samples import samples, split

VARIANTS=('heading','map','scene','both')


class Predictor(nn.Module):
    def __init__(self,variant):
        super().__init__()
        if variant not in VARIANTS:raise ValueError('unknown input')
        self.variant=variant
        width=2
        if variant in ('scene','both'):
            self.front=nn.Sequential(nn.Conv2d(3,8,5,2,2),nn.ReLU(),nn.MaxPool2d(2),
                nn.Conv2d(8,12,3,1,1),nn.ReLU(),nn.AdaptiveAvgPool2d((2,3)),nn.Flatten())
            width+=72
        if variant in ('map','both'):
            self.terrain=nn.Sequential(nn.Conv2d(3,6,3,2,1),nn.ReLU(),nn.MaxPool2d(2),
                nn.Conv2d(6,8,3,1,1),nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
            width+=32
        self.decision=nn.Sequential(nn.Linear(width,14),nn.ReLU(),nn.Linear(14,1))

    def forward(self,scene,chip,direction):
        features=[direction]
        if hasattr(self,'front'):features.append(self.front(scene))
        if hasattr(self,'terrain'):features.append(self.terrain(chip))
        return self.decision(torch.cat(features,1)).flatten()


def tensors(rows,flip=False):
    def images(key,size):
        x=np.stack([cv2.resize(r[key],size,interpolation=cv2.INTER_AREA) for r in rows])
        z=(torch.tensor(x).permute(0,3,1,2).contiguous().float()-110.)/64
        return z.flip(3) if flip else z
    angles=torch.tensor([r['direction']*math.pi/4 for r in rows])
    heading=torch.stack((torch.cos(angles)*(-1 if flip else 1),torch.sin(angles)),1)
    return (images('scene',(64,36)),images('chip',(32,32)),heading),torch.tensor(
        [r['label'] for r in rows],dtype=torch.float32)


def fit(rows,variant,seed,epochs):
    torch.manual_seed(seed)
    a,y=tensors(rows)
    b,_=tensors(rows,True)
    model=Predictor(variant)
    X=[torch.cat([left,right],0) for left,right in zip(a,b)]
    weight=(len(y)-y.sum())/y.sum()
    loss=nn.BCEWithLogitsLoss(pos_weight=weight)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.04)
    for _ in range(epochs):
        opt.zero_grad()
        l=loss(model(*X),y.repeat(2))
        l.backward()
        opt.step()
    return model.eval()


def score(y,logits):
    b=y==1
    warning=logits>0
    hit=int((warning & b).sum())
    false=int((warning & ~b).sum())
    pos=int(b.sum())
    neg=len(y)-pos
    return dict(blocked=pos,passed=neg,missed=pos-hit,false_alarm=false,
                balanced=round(.5*(hit/pos+1-false/neg),4) if pos and neg else None)


def experiment(rows,cut,epochs):
    left,right=split(rows,cut)
    report=dict(samples=len(rows),left=len(left),right=len(right),gap=len(rows)-len(left)-len(right),
                by_source=dict(Counter(s['source'] for s in rows)),cut=cut,epochs=epochs,
                revision=store.REV,enabled_for_control=False,folds={})
    for key,train,test in [('west_to_east',left,right),('east_to_west',right,left)]:
        section=report['folds'][key]=dict(train_sources=dict(Counter(r['source'] for r in train)),
                                           test_sources=dict(Counter(r['source'] for r in test)))
        if any(len({r['label'] for r in group})!=2 for group in (train,test)):
            section['skipped']='each region must have both classes'
            continue
        x,y=tensors(test)
        mirror,_=tensors(test,True)
        for variant in VARIANTS:
            scores=[]
            for seed in (21,53,92):
                model=fit(train,variant,seed,epochs)
                with torch.no_grad():
                    scores.append((model(*x)+model(*mirror))/2)
            section[variant]=score(y,torch.stack(scores).mean(0))
            print(key,variant,section[variant],flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--split-x',type=int,default=4000)
    parser.add_argument('--epochs',type=int,default=30)
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows=list(samples())
    if not 1<=args.epochs<=100 or not 64<args.split_x<6080:raise ValueError('参数越界')
    if not rows or set(r['label'] for r in rows)!={0,1}:raise ValueError('没有足够的走通和受阻样本')
    out=nav_observe.folder()
    report=experiment(rows,args.split_x,args.epochs)
    # Refit separately after evaluation. No cross-validation metric refers
    # to these deployment candidates. No executable pickle serialization.
    model=fit(rows,'both',21,args.epochs)
    report['parameters']=sum(p.numel() for p in model.parameters())
    np.savez_compressed(out/'scene-experiment.npz',**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    print('samples',len(rows),'params',report['parameters'],report['by_source'],flush=True)
    store.write_json(out/'scene-metrics.json',report)


if __name__=='__main__':main()
