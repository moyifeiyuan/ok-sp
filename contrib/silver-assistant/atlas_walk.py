"""A bounded ground approach. No blind interaction, progress is evidence-based."""
import time
from dataclasses import asdict
from atlas_store import WORLD as DATA,write_json,progress,mark
from client import Stop
def remember(fix,*,nearby=None,observation=None,ticket=None):
    data=dict(**asdict(fix),at=time.time())
    if ticket:data['ticket']=ticket
    if nearby is not None:data['nearby']=nearby
    if observation:data['observation']=observation
    write_json(DATA/'上次定位.json',data)
def go(c,m,loc,limit=26,*,waypoint=False):
    if not m.walkable:raise Stop('该点不适合地面自动走位')
    if progress().get(m.id) in ('操作待定','待核验','已确认'):raise Stop('这个点已经处理或需要核验')
    from field_runner import ready
    ready(c)
    pos=loc.stable(c)
    remember(pos)
    d=pos.distance(m)
    if d>260:raise Stop('距离超过 260 图像素，请先靠近对应的思维图钉')
    c.log(f'{m.id} 起点 {pos.x:.1f},{pos.y:.1f} 距离 {d:.1f}')
    stuck=0
    for i in range(limit):
        from gate_route import barrier,reason
        hit=barrier(c,pos,m,stalled=stuck>0)
        if hit:raise Stop(reason(hit))
        if d<=7:
            if not waypoint:mark(m.id,'到附近')
            return pos
        k=pos.direction(m)
        sec=max(.09,min(1.1,(d-4)/19))
        c.walk(k,sec)
        fresh=loc.stable(c)
        if fresh.distance(pos)>sec*43+13:raise Stop('位置跳变，终止导航')
        nd=fresh.distance(m)
        remember(fresh)
        c.log(f'位置 {fresh.x:.1f},{fresh.y:.1f} 剩余 {nd:.1f} 可靠点 {fresh.count}')
        if nd>d+7:raise Stop('方向与预期不一致')
        stuck=stuck+1 if d-nd<1.4 else 0
        if stuck>=2:
            if not waypoint:mark(m.id,'受阻')
            raise Stop('重复受阻，可能有墙体或楼层差')
        pos,d=fresh,nd
    raise Stop('达到本段步数上限')


def inspect_stop(c,at,m,d):
    from atlas_cv import Locator
    from collect_view import report
    end,cue,label=Locator().stable(c,with_cue=True)
    observation=report(at,end,cue,label)
    remember(end,nearby=cue,observation=observation)
    d.update(last=[end.x,end.y],distance=round(end.distance(m),2),
             nearby=cue,observation=observation,interacted=False,collected=False)
    return end


def gold_matches(f,m,cue):
    import math
    from atlas_store import SIMPLE
    from oksp_signals import angle_gap
    if (m.item not in SIMPLE or not m.walkable or cue.get('color')!='gold'
            or cue.get('reach')!='near' or type(cue.get('angle')) not in (int,float)
            or f.count<16 or not f.error<=.8 or not 2.5<=f.distance(m)<=7):return False
    heading=math.degrees(math.atan2(m.y-f.y,m.x-f.x))
    return angle_gap(f.angle+cue['angle']-90,heading)<=16


def fine_step(c,at,m,d,f):
    """A bearing may guide one short step. It never authorizes an interaction."""
    import chest_run as ch
    import oksp_chest as ui
    from oksp_receipt import LocalOCR
    from oksp_signals import nearby
    from vision import exploring
    import numpy as np
    if (d.get('observation') or d.get('gold_step') or d.get('nearby',{}).get('hook_prompt') or d['steps']>=64
            or not gold_matches(f,m,d.get('nearby',{})) or ch.paths.obstructed(f,[m],ch.paths.failed())):return f
    if any(q.id!=m.id and q.kind=='宝箱' and f.distance(q)<=14 for q in at.db.values()):return f
    from field_runner import ready
    if ready(c):raise Stop('跑图角色已切换，请重新核实方向')
    a=c.grab()
    c.hold(.18)
    b=c.grab()
    if not exploring(a) or not exploring(b) or np.array_equal(a[:1000],b[:1000]):return f
    if not gold_matches(f,m,nearby(a,b)):return f
    ocr=LocalOCR()
    if any(ui.read_prompt(frame,ocr).kind!=ui.NONE for frame in (a,b)):return f
    d.update(gold_step=True,steps=d['steps']+1)
    ch.checkpoint(d)
    c.walk(f.direction(m),max(.10,min(.22,(f.distance(m)-1.2)/18)))
    c.hold(.24)
    new=inspect_stop(c,at,m,d)
    if new.distance(f)>6:raise Stop('金圈微调后位置跳变')
    d['gold_gain']=round(f.distance(m)-new.distance(m),2)
    return new


def navigate(c,at,m,d):
    """Automatic walk without any puzzle, attack or interaction authority."""
    import chest_run as ch
    if not m.walkable or m.id!=d['target']:raise Stop('不支持该走位目标')
    if progress().get(m.id) in ch.FINAL:raise Stop('这个点已经处理或需要核验')
    c.begin()
    f=ch.position(c,walk_only=True)
    if 'start' not in d:
        if f.distance(m)>260:raise Stop('距离超过 260 图像素，请先靠近对应的思维图钉')
        d.update(start=[f.x,f.y],last=[f.x,f.y])
    elif f.distance(ch.point(*d['last']))>24:
        raise Stop('与走位断点距离过远，未继续')
    ch.checkpoint(d)
    if f.distance(m)>7 and not d.get('reason'):
        try:f=ch.travel(c,m,f,d)
        except ch.Blocked as e:
            d.update(phase='受阻',reason=str(e))
            ch.checkpoint(d)
    if d.get('reason') and m.dist(*d['last'])>16:
        return m.id+' '+d['reason']
    end=inspect_stop(c,at,m,d)
    if not d.get('reason') and end.distance(m)<=7:
        try:ch.check_gate(c,end,m,m,d)
        except ch.Blocked as e:d['reason']=str(e)
    if not d.get('reason') and end.distance(f)<=3 and end.distance(m)<=7:
        f=end
        end=fine_step(c,at,m,d,end)
        if d.get('gold_step') and end.distance(f)<=6:
            f=end
            try:ch.check_gate(c,end,m,m,d)
            except ch.Blocked as e:d['reason']=str(e)
    note='  现场 F · '+d['observation']['prompt'] if d['observation'] else '  未核实交互提示'
    if d.get('reason') or end.distance(m)>7 or end.distance(f)>3:
        d.update(phase='受阻',reason=d.get('reason','停步后位置变化，未标记到达'))
        ch.checkpoint(d)
        return m.id+' '+d['reason']+note
    d['phase']='到附近'
    ch.checkpoint(d)
    mark(m.id,'到附近')
    return f'{m.id} 已到平面附近，请核对高度。未发送交互键'+note
