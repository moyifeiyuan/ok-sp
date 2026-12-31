"""Walk and observe a puzzle. Only the separate Safe transaction can press F."""
import hashlib
import json
import math
import time

import atlas_store as store
import chest_run as ch
import field_runner
import safe_task as safe
import wall_vision as visual
from growth import ensure
from vision import exploring

POINT = 'SP2471'
FILE = '锁箱线索.json'
COMPLETE = '线索已核实'


def validate(m):
    # Check the local marker against the measured standing position, not just its name.
    if m.id != POINT or m.zone != '临河区' or m.floor != 'surface' or not m.dist(3686.8, 527.7) < 4:
        raise ValueError('墙面线索目前只支持临河区 SP2471')
    safe.validate(m)


def saved():
    path = store.WORLD / FILE
    if not path.is_file():
        return {}
    ensure(path.stat().st_size <= 16384, '锁箱线索存档过大')
    d = json.loads(path.read_text('utf-8-sig'))
    ensure(isinstance(d, dict), '锁箱线索记录无法读取')
    return d


def _proof(clue):
    if not isinstance(clue, dict) or clue.get('reference_match') is not True:
        return False
    digits = clue.get('digits')
    scores = clue.get('scores')
    boxes = clue.get('boxes')
    interval = clue.get('interval')
    return (isinstance(digits, str) and digits.isascii() and digits.isdigit() and len(digits) == 4
            and isinstance(scores, list) and len(scores) == 2
            and all(type(v) in (int, float) and .70 <= v <= 1 for v in scores)
            and type(interval) in (int, float) and .10 <= interval <= 4
            and isinstance(boxes, list) and len(boxes) == 2
            and all(isinstance(rect, (list, tuple)) and len(rect) == 4
                    and all(type(n) is int for n in rect)
                    and 0 < rect[0] < rect[2] < 1920 and 0 < rect[1] < rect[3] < 1080
                    for rect in boxes)
            and visual.overlap(*boxes) >= .75)


def complete(d, ticket):
    arrival = d.get('arrival')
    if not isinstance(arrival, dict) or not _proof(d.get('clue')):
        return False
    return (d.get('ticket') == ticket and d.get('target') == POINT and d.get('phase') == COMPLETE
            and d.get('revision') == store.REV and d.get('interacted') is False and d.get('solved') is False
            and arrival.get('prompt_verified') is True and arrival.get('status') == '到附近'
            and arrival.get('interacted') is False and arrival.get('solved') is False
            and type(arrival.get('meters')) is int and 0 <= arrival['meters'] <= 4)


def _angle(a, b):
    return abs((a-b+180) % 360-180)


def _local(m, f):
    return (-12.5 <= f.x-m.x <= 10.5 and -25 <= f.y-m.y <= 5
            and f.count >= 14 and 0 <= f.error < .83 and math.isfinite(f.angle))


def _check(m, f):
    ensure(store.progress().get(m.id) not in ch.FINAL, '该目标已处理或待核验')
    ensure(_local(m, f), '离开已核实的锁箱巷道或定位不可靠')


def observe(c, m, f):
    """Use two distinct, consecutive frames. No reference enters the digit reader."""
    previous = None
    seen = set()
    for _ in range(3):
        frame = c.grab()
        stamp = time.monotonic()
        ensure(exploring(frame) and safe.tracked(frame), '锁箱追踪或探索画面变化')
        now = visual.candidate(visual.examine(frame))
        if now:
            seen.add(now['digits'])
            ensure(len(seen) == 1, '不同帧的墙面数字冲突')
            now.update(time=stamp, image=hashlib.sha256(frame[:1000].tobytes()).digest())
            if visual.repeated(previous, now):
                g = ch.position(c, f, walk_only=True)
                _check(m, g)
                ensure(g.distance(f) < 1.7 and _angle(g.angle, f.angle) < 2
                       and safe.tracked(c.grab()), '读数字期间位置或朝向变化')
                return dict(digits=now['digits'], reference_match=now['digits'] == m.code,
                            position=[g.x, g.y, g.angle], observed_at=time.time(),
                            boxes=[previous['rect'], now['rect']],
                            scores=[previous['score'], now['score']],
                            interval=round(stamp-previous['time'], 2))
        previous = now
        c.hold(.22)
    ensure(not seen or seen == {m.code}, '墙面读数与本机线索有冲突，停止调查')


def _recent(d, c, m, f):
    # A saved read can finish a survey but can never authorise an unlock.
    if (d.get('target') != m.id or d.get('revision') != store.REV or
            d.get('pid') != c.pid or d.get('hwnd') != c.hwnd or not _local(m, f)):
        return False
    stamp = d.get('at')
    pos = d.get('last')
    return (type(stamp) in (int, float) and 0 <= time.time()-stamp <= 150
            and isinstance(pos, list) and len(pos) == 3 and all(
                type(t) in (int, float) and math.isfinite(t) for t in pos)
            and math.dist((f.x, f.y), pos[:2]) < 3 and _angle(f.angle, pos[2]) < 5)


def _returning(d, m):
    clue = d.get('clue')
    return (d.get('phase') in ('回到箱前', '原地核验') and _proof(clue)
            and clue.get('digits') == m.code
            and type(clue.get('observed_at')) in (int, float)
            and 0 <= time.time()-clue['observed_at'] <= 150
            and d.get('interacted') is False and d.get('solved') is False)


def _step(c, m, f, goal):
    _check(m, f)
    distance = f.distance(goal)
    ensure(distance < 18, '线索路线单步过远')
    if distance <= 2:
        return f
    ensure(field_runner.profile().is_file(), '需先标定步行跑图角色')
    field_runner.ready(c)
    here = ch.position(c, f, walk_only=True)
    _check(m, here)
    ensure(here.distance(f) < 1.6 and _angle(here.angle, f.angle) < 3
           and safe.tracked(c.grab()), '走位前的朝向、位置或锁箱任务变化')
    distance = here.distance(goal)
    ensure(distance < 18, '线索路段发生变化')
    if distance <= 2:
        return here
    key = here.direction(goal)
    seconds = min(.96, max(.14, (distance-1.35)/14))
    c.walk(key, seconds)
    c.hold(.6)
    now = ch.position(c, here, walk_only=True)
    _check(m, now)
    ensure(now.distance(here) < 20 and (now.distance(goal) < 2 or now.distance(goal) < distance-1),
           '锁箱巷道受阻，停止重复走位')
    return now


def _arrival(c, m, f):
    # Read-only retries tolerate a fading menu. Never correct by walking at this stage.
    previous = None
    for _ in range(3):
        c.hold(.85)
        here = ch.position(c, f, walk_only=True)
        _check(m, here)
        ensure(here.distance(f) < 1.6 and _angle(here.angle, f.angle) < 2, '复核时位置变化')
        here, result = safe.survey_arrival(c, m, here, allow_move=False)
        distance = result['meters']
        if distance is not None:
            ensure(previous is None or previous == distance, '回到箱前的距离读数冲突')
            previous = distance
            if result['prompt_verified'] or distance > 4:
                break
    return here, result


def survey(c, at, m, ticket, *, for_unlock=False):
    validate(m)
    ensure(store.progress().get(m.id) not in ch.FINAL, '已处理或需要核验')
    c.begin()
    f = ch.position(c, walk_only=True)
    old = saved()
    recent = _recent(old, c, m, f)
    returning = recent and not for_unlock and _returning(old, m)
    report = dict(target=m.id, ticket=ticket, revision=store.REV, pid=c.pid, hwnd=c.hwnd,
                  start=[f.x, f.y, f.angle], interacted=False, solved=False, steps=0)

    def record(phase):
        report.update(phase=phase, at=time.time(), last=[f.x, f.y, f.angle])
        store.write_json(store.WORLD / FILE, report)
        c.log('锁箱线索　'+phase)

    def walk(goal, phase):
        nonlocal f
        f = _step(c, m, f, goal)
        report['steps'] += 1
        record(phase)

    def offset(x, y):
        return ch.point(m.x+x, m.y+y)

    # Distances and angle bands refer to recorded minimap fixes on this local map.
    corner = offset(2.3, -7.8)
    side = offset(5.5, -12.4)
    in_lane = _local(m, f) and (f.distance(corner) < 4 or f.distance(side) < 3)
    if returning:
        ensure(safe.tracked(c.grab()), '返回时锁箱追踪已变化')
        report.update(clue=old['clue'], resumed_from=old.get('ticket'))
    else:
        if not in_lane and (f.distance(m) >= 6 or not safe.prompt(c.grab(), m)):
            record('寻路')
            ch.approach_puzzle(c, at, m, ticket)
            f = ch.position(c, walk_only=True)
        _check(m, f)
        at_box = f.distance(m) < 6 and safe.prompt(c.grab(), m)
        ensure(at_box or (in_lane and safe.tracked(c.grab())), '未核实箱前或巷道起点')
        record('寻找数字')
        clue = observe(c, m, f)
        if not clue and at_box and -54 <= f.angle <= -25:
            walk(offset(-.5, -12), '寻找数字')
            ensure(f.distance(corner) < 4, '未抵达观察点')
            clue = observe(c, m, f)
        if not clue and f.distance(corner) < 4 and -46 <= f.angle <= -27:
            walk(offset(7.5, -13), '寻找数字')
            ensure(f.distance(side) < 3, '未到右侧墙角')
            clue = observe(c, m, f)
        if not clue:
            record('墙面未核实')
            return f, report
        report['clue'] = clue
        if not clue['reference_match']:
            record('线索冲突')
            return f, report

    # The saved phase never selects an input. Recompute every leg from a live fix.
    record('回到箱前')
    if f.distance(m) > 10 and f.distance(side) < 3:
        walk(corner, '回到箱前')
    for goal in (offset(.5, -1), offset(1, 1.6)):
        if f.distance(m) < 6 and safe.prompt(c.grab(), m):
            break
        if f.distance(goal) > 2:
            walk(goal, '回到箱前')
    ensure(f.distance(m) < 7, '返回锁箱时偏离目标')
    record('原地核验')
    f, result = _arrival(c, m, f)
    _check(m, f)
    report['arrival'] = result
    record(COMPLETE if result['prompt_verified'] else '返回未核实')
    return f, report


def run(c, at, m, ticket):
    _, d = survey(c, at, m, ticket)
    if not complete(d, ticket):
        return m.id+' '+d['phase']+'，没有按 F'
    ensure(store.progress().get(m.id) not in ch.FINAL, '锁箱进度变化')
    store.mark(m.id, '到附近')
    return f"{m.id} 墙面读数 {d['clue']['digits']}，已核实箱前 {d['arrival']['meters']} 米。未按 F、未开箱"
