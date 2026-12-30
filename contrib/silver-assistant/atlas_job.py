"""A worker can run bounded game tasks. The main GUI stays unelevated."""
import sys,json,time,threading,subprocess,re,uuid
from pathlib import Path
from atlas_store import WORLD,DATA,ROOT,Atlas,write_json
from session_start import game,Instance
from client import ct,api,con,gui,Stop,down

STATE=DATA/'任务摘要.json'
CANCEL=DATA/'停止请求.json'
OPS={'gridgrip','gridcanopy','gridcore','gridlift','gatherroute','gather','collect','wall','river','recover','prism','gateview','gateaim','puzzle','safe','chests','hunt','wolves','requirements','train','daily','claim','fight','inspect','liquid','book','walk','chest','locate'}

def launch(op,ident,points):
    if op not in OPS:raise Stop('不支持的操作')
    from win32com.shell import shell,shellcon
    g=game()
    if g.state!='ready':raise Stop('请展开唯一的白银之城窗口，允许其他窗口遮住游戏')
    if Instance('survey').exists() or Instance('surveyRequest').exists(): raise Stop('另一项后台任务尚未结束')
    elevated=op not in ('locate','gateview') and not ct.windll.shell32.IsUserAnAdmin()
    if elevated and g.admin is None: raise Stop('不能核实游戏权限')
    ticket=uuid.uuid4().hex
    args=['-E','-s',str(ROOT/'atlas_job.py'),op,ident or '-',json.dumps(points,separators=(',',':')),ticket,str(g.pid)]
    exe=str(Path(sys.executable).with_name('pythonw.exe'))
    proc=shell.ShellExecuteEx(fMask=shellcon.SEE_MASK_NOCLOSEPROCESS,lpVerb='runas' if elevated and g.admin else 'open',
        lpFile=exe,lpParameters=subprocess.list2cmdline(args),lpDirectory=str(ROOT),nShow=con.SW_SHOWNORMAL)
    return ticket,proc['hProcess']

def outcome(op,ident,ticket,exc=None):
    # Check durable state even on exceptions between input and receipt.
    if op=='gridgrip':
        import grid_grip
        d=grid_grip.record()
        if d.get('phase') in grid_grip.PENDING:return '待核验'
        if exc is None and not grid_grip.complete(d,ticket):return '目标未达'
    if op=='gridcanopy':
        import grid_canopy
        d=grid_canopy.record()
        if d.get('phase')=='上伞待核验':return '待核验'
        if exc is None and not grid_canopy.complete(d,ticket):return '目标未达'
    if op=='gridcore' and exc is None:
        import grid_core
        if not grid_core.complete(grid_core.record(),ticket):return '目标未达'
    if op=='gridlift':
        import grid_lift
        d=grid_lift.record()
        if d.get('ticket')==ticket and d.get('phase')=='升跃待核验':return '待核验'
        if exc is None and not grid_lift.complete(d,ticket):return '目标未达'
    if op=='gatherroute' and exc is None:
        import material_route as route,collection
        if not route.complete(collection.load(route.FILE),ticket):return '目标未达'
    if op=='gather' and exc is None:
        from material_trip import saved,complete
        if not complete(saved(),ident,ticket):return '目标未达'
    if op=='wall' and exc is None:
        from wall_clue import saved,complete
        if not complete(saved(),ticket):return '目标未达'
    if op=='puzzle' and exc is None:
        path=WORLD/'机关寻路.json'
        status=json.loads(path.read_text('utf8')) if path.is_file() else {}
        if (status.get('ticket')==ticket and status.get('target')==ident and
                status.get('phase') in ('复核楼层','距离未核实','交互未核实')):return '目标未达'
    if op=='prism':
        from prism_task import outcome as prism_result
        return prism_result(ticket,exc)
    if op=='river':
        from river_hunt import status as river_status
        return river_status(ticket,exc)
    if op=='hunt':
        from wolf_hunt import Job
        return Job(ticket).status(exc)
    if op=='train':
        from growth import TrainingPending,GoalUnmet,training_pending
        if isinstance(exc,TrainingPending) or training_pending(ident):return '待核验'
        if isinstance(exc,GoalUnmet):return '目标未达'
    if op=='safe':
        from atlas_store import progress
        state=progress().get(ident)
        if state in ('待核验','操作待定'):return '待核验'
        if exc is None and state!='已确认':return '目标未达'
    if op in ('chest','liquid','chests','collect'):
        from atlas_store import progress
        states=progress()
        if op in ('chests','collect'):
            path=WORLD/'宝箱巡查.json'
            d=json.loads(path.read_text('utf8')) if path.is_file() else {}
            if d.get('pending') or any(states.get(k) in ('待核验','操作待定') for k in d.get('uncertain',[])):
                return '待核验'
            if exc is None and (d.get('ticket')!=ticket or d.get('phase')!='达到目标'):
                return '目标未达'
        elif states.get(ident) in ('待核验','操作待定') or (exc is None and states.get(ident)!='已确认'):
            return '待核验'
    return '停止' if exc is not None else '结束'

def worker(op,ident,encoded,ticket,pid):
    if op not in OPS or not re.fullmatch('[a-f0-9]{32}',ticket):return
    from daily_survey import SurveyCancel
    from today_run import DailyRun
    from atlas_actions import operate
    stop=SurveyCancel()
    done=threading.Event()
    lock=Instance('survey')
    def report(msg,stage='执行中'):
        write_json(STATE,dict(ticket=ticket,op=op,target=ident,stage=stage,result=msg[:160],time=time.strftime('%m-%d %H:%M:%S')))
    def cancelled():
        if CANCEL.exists():
            try:return json.loads(CANCEL.read_text('utf8'))==ticket
            except (ValueError,OSError):return True
        return False
    def watch():
        while not done.wait(.05):
            if cancelled():
                stop.reason='用户停止任务'
                stop.set()
                return
            if stop.observe(down(con.VK_F9),gui.GetForegroundWindow(),g.hwnd):return
    if not lock.claim(False):return
    try:
        report('正在检查游戏窗口')
        g=game()
        if g.state!='ready' or g.pid!=int(pid):raise Stop('游戏发生变化，请重试')
        if op not in ('locate','gateview') and (g.admin is None or (g.admin and not ct.windll.shell32.IsUserAnAdmin())):
            raise Stop('没有得到所需权限')
        at=Atlas()
        points=json.loads(encoded)
        if op in ('gateview','gateaim'):
            from gate_view import validate as validate_gate,run as gate_run
            if points!=[] or ident not in at.db:raise Stop('无效的电门参数')
            validate_gate(at.db[ident])
        elif op in ('gridgrip','gridcanopy','gridcore','gridlift'):
            import grid_lift
            if points!=[] or ident!=grid_lift.TARGET:raise Stop('无效的教堂电网参数')
            grid_lift.permitted(at.db.get(ident))
        elif op=='prism':
            from prism_task import validate as validate_prism,run as go_prism
            if points!=[] or ident!='SP2998':raise Stop('无效的光釜参数')
            validate_prism(at.db.get(ident))
        elif op=='wall':
            from wall_clue import validate as validate_wall,run as run_wall
            if points!=[] or ident not in at.db:raise Stop('无效的墙面线索参数')
            validate_wall(at.db[ident])
        elif op=='safe':
            from safe_task import validate as validate_safe,run as run_safe
            if points!=[] or ident not in at.db:raise Stop('无效的锁箱参数')
            validate_safe(at.db[ident])
        elif op=='puzzle':
            from atlas_guide import is_puzzle
            from chest_run import approach_puzzle
            if not (points==[] or (isinstance(points,list) and len(points)==1 and points[0] is True)) or ident not in at.db or not is_puzzle(at.db[ident]) or not at.db[ident].walkable:
                raise Stop('无效的机关寻路参数')
        elif op=='gatherroute':
            import material_route
            if (ident!='-' or type(points)!=list or len(points) not in (2,3)
                    or (len(points)==3 and points[2] is not True)):raise Stop('路线参数异常')
            material_route.validate(*points[:2])
        elif op=='gather':
            import material_trip
            if points!=[]:raise Stop('不接受自定义路线')
            material_trip.target(at,ident)
        elif op=='collect':
            import collection
            if ident!='-' or type(points)!=list or len(points)!=2:raise Stop('无效的自动收集参数')
            from chest_run import validate as validate_collection
            validate_collection(at,points[0],[],points[1])
            collection.guard(*points)
        elif op=='chests':
            from chest_run import validate,collect
            if ident!='-' or type(points)!=list or len(points) not in (2,3):raise Stop('无效的巡查参数')
            validate(at,*points)
            if not any(m.kind=='宝箱' for m in at.db.values()):raise Stop('当前地图未载入宝箱点位，未操作')
        elif op=='train':
            from party_plan import roster
            if ident not in roster() or not isinstance(points,list) or (len(points)!=1 and not (ident=='厄什栗' and len(points)==2 and points[0]==41 and points[1] is True)) or type(points[0])!=int or not 1<=points[0]<=99:
                raise Stop('必须提供合法角色和目标等级')
        elif op in ('river','recover','book','locate','inspect','wolves','hunt','requirements','daily','claim','fight'):
            if ident!='-' or points!=[]:raise Stop('参数不正确')
        elif op=='walk':at.resolve_walk(ident)
        elif ident not in at.db:raise Stop('未找到地图编号')
        auto_walk=op=='walk' and points==[] and ident.startswith('SP')
        if auto_walk:
            walk_state=dict(mode='walk',ticket=ticket,steps=0,reroutes=0,target=ident,phase='寻路')
        def action(c):
            if c.pid!=g.pid or c.hwnd!=g.hwnd: raise Stop('窗口已变化')
            if op in ('gateview','gateaim'):
                if op=='gateaim':c.begin()
                result=gate_run(c,at.db[ident],op=='gateaim')
                write_json(WORLD/'电门视角.json',dict(ticket=ticket,**result))
                state='对准' if result['aligned'] else '有偏差'
                return f"{ident} {state}，横纵偏差 {result['offset']}，调整 {result['moves']} 次。未操作机关"
            if auto_walk:
                from atlas_walk import navigate
                return navigate(c,at,at.db[ident],walk_state)
            if op=='river':
                from river_hunt import run as go_river
                return go_river(c,at,ticket)
            if op=='recover':
                from recover_pin import run as recover
                return recover(c,at,ticket)
            if op=='gridgrip':
                import grid_grip
                return grid_grip.run(c,at,ticket)
            if op=='gridcanopy':
                import grid_canopy
                return grid_canopy.run(c,at,ticket)
            if op=='gridcore':
                import grid_core
                return grid_core.run(c,at,ticket)
            if op=='gridlift':return grid_lift.run(c,at,ticket)
            if op=='prism':return go_prism(c,at,ticket)
            if op=='hunt':
                from wolf_hunt import run as hunt
                return hunt(c,ticket)
            if op=='wall':return run_wall(c,at,at.db[ident],ticket)
            if op=='safe':return run_safe(c,at,at.db[ident],ticket)
            if op=='puzzle':return approach_puzzle(c,at,at.db[ident],ticket,defend=bool(points))
            if op=='gatherroute':return material_route.run(c,at,*points[:2],ticket,defend=len(points)==3)
            if op=='gather':return material_trip.run(c,at,ident,ticket)
            if op=='collect':return collection.run(c,at,*points,ticket)
            if op=='chests':return collect(c,at,*points[:2],ticket=ticket,safes=points[2] if len(points)>2 else False)
            if op in ('inspect','wolves','requirements','train','daily','claim','fight'):
                from growth import begin_idle,inspect
                if op not in ('train','wolves'):begin_idle(c)
                else:c.begin()
                if op=='inspect':return inspect(c)
                if op=='wolves':
                    from growth import wolf_source
                    return wolf_source(c)
                if op=='requirements':
                    from growth import requirements
                    return requirements(c)
                if op=='train':
                    from growth import check_training,train
                    check_training(ident,points[0])
                    if ident=='厄什栗' and points[0]==41:
                        from ash_flow import run
                        return run(c,ident,points[0],allow_blue=len(points)==2)
                    return train(c,ident,points[0])
                from game_tasks import fight,daily
                return fight(c) if op=='fight' else daily(c,op=='claim')
            if op!='locate':c.begin()
            return operate(c,op,at,ident,points)
        if auto_walk or op in ('gridgrip','gridcanopy','gridcore','gridlift','gatherroute','gather','wall','river','recover','train','wolves','hunt','collect','chests','puzzle','safe','prism'):
            from resumable import run_resumable,TaskReader
            result=run_resumable(g,cancelled,report,action,TaskReader,timeout=1800 if op in ('chests','collect') else 480 if op in ('wall','puzzle','safe','prism') else 960 if op in ('train','hunt','river','gatherroute') else 160)
        else:
            if cancelled():raise Stop('任务已取消')
            if stop.observe(down(con.VK_F9),gui.GetForegroundWindow(),g.hwnd):raise Stop(stop.reason)
            threading.Thread(target=watch,daemon=True).start()
            reader=DailyRun
            if op=='gateview':
                from bg_capture import Reader
                reader=Reader
            if op in ('gateaim','walk'):
                from resumable import TaskReader
                reader=TaskReader
            with reader(stop,report,timeout=65 if op in ('gateview','gateaim') else 150) as c:result=action(c)
        stage=outcome(op,ident,ticket)
        if auto_walk and walk_state.get('phase')!='到附近':stage='目标未达'
        report(result,stage)
    except Exception as exc:
        try:stage=outcome(op,ident,ticket,exc)
        except Exception:stage='停止'
        report(str(exc) or type(exc).__name__,stage)
    finally:
        done.set()
        lock.close()

if __name__=='__main__' and len(sys.argv)==6:
    worker(*sys.argv[1:])
