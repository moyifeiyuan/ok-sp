"""Local Python task queue. No open network socket on import."""
import copy,json,threading,time,math
from dataclasses import asdict,replace
from atlas_store import Atlas,WORLD,DATA,progress,write_json,SIMPLE
from party_plan import roster,plans,manual,explain,MODES,validate
from atlas_job import launch,STATE,CANCEL,game
from client import Stop
from atlas_actions import path_for,can_hold
import win32event

VERSION='2.18.0'
TASKS={'GridGrip':'gridgrip','GridCanopy':'gridcanopy','GridCore':'gridcore','GridLift':'gridlift','GatherRoute':'gatherroute','Gather':'gather','CollectAll':'collect','WallClue':'wall','RiverHunt':'river','Recover':'recover','ChestProof':None,'HuntProof':None,'Prism':'prism','GateView':'gateview','GateAim':'gateaim','Status':None,'Map':None,'Team':None,'Locate':'locate','Inspect':'inspect','Hunt':'hunt','WolfSource':'wolves','Walk':'walk',
       'Chest':'chest','ChestRun':'chests','Puzzle':'puzzle','Safe':'safe','Liquid':'liquid','SelectBook':'book','Daily':'daily','Claim':'claim','Fight':'fight','Train':'train'}
UNFINISHED={'待核验':'pending_review','目标未达':'incomplete'}
READ_ONLY={'ChestProof','HuntProof','GateView','Status','Map','Team','Locate'}
KEYS={'GridGrip':{'id'},'GridCanopy':{'id'},'GridCore':{'id'},'GridLift':{'id'},'GatherRoute':{'material','count','defend'},'Gather':{'id'},'CollectAll':{'count','safes'},'WallClue':{'id'},'ChestProof':{'id'},'HuntProof':{'ticket'},'Prism':{'id'},'GateView':{'id'},'GateAim':{'id'},'Map':{'x','y','query','kind','zone','layer','limit','hide_done','route'},
      'Team':{'mode','core','levels','team'},'Walk':{'id','via'},'Chest':{'id','via'},'ChestRun':{'count','ids','safes'},'Puzzle':{'id','defend'},'Safe':{'id'},'Liquid':{'id','via'},
      'Train':{'character','max_level','allow_blue'}}
def check(value,why):
    if not value:raise ValueError(why)
def prepare(at,name,p):
    check(isinstance(name,str) and name in TASKS,'未知任务')
    check(isinstance(p,dict),'params 必须为对象')
    allowed=KEYS.get(name,set())|({'commit'} if name not in READ_ONLY else set())
    check(all(k in allowed for k in p),'不支持的参数')
    for k in ('commit','hide_done','route','defend'):
        if k in p:check(type(p[k]) is bool,k+' 必须为布尔值')
    if name in ('GridGrip','GridCanopy','GridCore','GridLift'):
        import grid_lift
        check(p.get('id')==grid_lift.TARGET,'请选择北教堂区 SP2283')
        point=at.db.get(grid_lift.TARGET)
        grid_lift.validate(point)
        if p.get('commit'):grid_lift.permitted(point)
    if name=='WallClue':
        from wall_clue import validate as validate_wall
        ident=p.get('id')
        check(type(ident)==str and ident in at.db,'请选择临河区 SP2471')
        validate_wall(at.db[ident])
        if p.get('commit'):
            check(progress().get(ident) not in ('已确认','操作待定','待核验'),'已处理或需要核验')
    if name=='ChestProof':
        from chest_run import eligible
        ident=p.get('id')
        check(type(ident)==str and ident in at.db and eligible(at.db[ident]),'需要本机地图的地面普通箱编号')
    if name=='HuntProof':
        from wolf_hunt import valid_ticket
        check(valid_ticket(p.get('ticket')),'请指定本次寻怪的凭据编号')
    if name in ('GateView','GateAim'):
        from gate_view import GATE,validate as validate_gate
        check(type(p.get('id'))==str and p['id']==GATE and GATE in at.db,'只支持标定过的 SP3555 电门')
        validate_gate(at.db[p['id']])
        if name=='GateAim' and p.get('commit'):
            check(progress().get(p['id']) not in ('已确认','操作待定','待核验'),'已处理或待核验')
    if name=='GatherRoute':
        import material_route
        material_route.validate(p.get('material'),p.get('count',3))
    if name=='Gather' and ('id' in p or p.get('commit')):
        from material_trip import target
        target(at,p.get('id'))
    if name in ('ChestRun','CollectAll'):
        from chest_run import validate as validate_chests
        validate_chests(at,p.get('count',3),p.get('ids',[]),p.get('safes',False))
    if name=='Prism':
        from prism_task import POINT,validate as validate_prism
        check(p.get('id')==POINT and POINT in at.db,'暂只支持 SP2998 的调查和登台')
        validate_prism(at.db[POINT])
        if p.get('commit'):
            check(progress().get(POINT) not in ('已确认','操作待定','待核验'),'已处理或待核验')
    if name in ('Puzzle','Safe'):
        from atlas_guide import is_puzzle
        ident=p.get('id')
        check(type(ident)==str and ident in at.db and is_puzzle(at.db[ident]),'需要地图上的解谜点或游戏锁箱编号')
        if name=='Safe':
            from safe_task import validate as validate_safe
            validate_safe(at.db[ident])
            if p.get('commit'):
                from safe_task import pending_reason
                reason=pending_reason()
                check(not reason,reason)
        if p.get('commit'):
            check(at.db[ident].walkable,'仅已核实的地面点支持寻路')
            check(progress().get(ident) not in ('已确认','操作待定','待核验'),'已处理或需要核验')
    if name in ('Walk','Chest','Liquid'):
        ident=p.get('id')
        if name=='Walk' and isinstance(ident,str) and ident.startswith('PIN_'):at.resolve_walk(ident)
        check(type(ident)==str and ident in at.db,'未知点位')
        m=at.db[ident]
        path_for(m,p.get('via',[]))
        check(name!='Chest' or (m.item in SIMPLE and m.walkable),'此点无法用 F 开箱')
        check(name!='Liquid' or can_hold(m),'此点不支持液银试抓')
        check(progress().get(ident) not in ('已确认','操作待定','待核验'),'此点已处理或需要核验')
    if name=='Train':
        who=p.get('character')
        check(isinstance(who,str) and who in roster(),'请指定当前选中的已拥有角色')
        check(type(p.get('max_level'))==int and 1<=p['max_level']<=99,'请指定目标等级')
    if name=='Train' and 'allow_blue' in p:
        check(type(p['allow_blue']) is bool and p['character']=='厄什栗' and p['max_level']==41,'蓝色经验书只适用于厄什栗 41 级任务')
    if name=='Team':
        levels=validate(p['levels']) if 'levels' in p else roster()
        if 'team' in p:
            check(isinstance(p['team'],list) and all(type(x)==str for x in p['team']),'team 需要四个角色名')
            manual(levels,p['team'])
        else:
            check(p.get('mode',MODES[0]) in MODES and p.get('core','不限') in ['不限',*levels],'用途或必带角色不在名单中')
    if name=='Map':
        for k in ('query','kind','zone','layer'):
            if k in p:check(type(p[k]) is str and len(p[k])<=80,'地图筛选参数错误')
        for k in ('x','y'):
            if k in p:check(type(p[k]) in (int,float) and 0<=p[k]<(6144 if k=='x' else 4096),'坐标应在地图内')
        check(('x' in p)==('y' in p),'请同时指定 x 和 y')
        check(type(p.get('limit',10)) is int and 1<=p.get('limit',10)<=100,'每页 1 到 100 个点')
        check(p.get('layer','surface') in ['全部',*at.layers],'楼层不存在')
def get_json(path):
    if not path.is_file():return None
    return json.loads(path.read_text(encoding='utf8'))
def snapshot():
    g=game()
    return dict(version=VERSION,game=g.state,last_fix=get_json(WORLD/'上次定位.json'),last_task=get_json(STATE),
                gather=get_json(WORLD/'材料走访.json'),prism=get_json(WORLD/'光釜进度.json'),hunt=get_json(WORLD/'寻怪材料.json'),training=get_json(DATA/'厄什栗断点.json'),chests=get_json(WORLD/'宝箱巡查.json'),
                wall=get_json(WORLD/'锁箱线索.json'),river=get_json(WORLD/'河岸巡猎.json'),puzzle=get_json(WORLD/'机关寻路.json'),safe=get_json(WORLD/'锁箱任务.json'),
                completed=sum(s=='已确认' for s in progress().values()),tasks=list(TASKS))
def process(at,name,p,cancel,control,notify):
    prepare(at,name,p)
    if name=='Status':return snapshot()
    if name=='GridGrip' and not p.get('commit'):
        import grid_grip as grip
        return dict(preview=True,task=name,target=p['id'],action='未发送输入',solved=False,collected=False,
                    flight_configured=(WORLD/(grip.FILE+'.npz')).is_file(),last_phase=grip.record().get('phase'),
                    scope='西台伞面飞向核心木板，校准站位并抓取一次。已握持时仅复核。不投掷或开箱')
    if name=='GridCanopy' and not p.get('commit'):
        import grid_canopy as canopy
        return dict(preview=True,task=name,target=p['id'],action='未发送输入',solved=False,collected=False,
                    views_configured=(WORLD/(canopy.FILE+'.npz')).is_file(),last_phase=canopy.record().get('phase'),
                    scope='仅从上层落点或沿途检查点走到西侧伞面，不操作核心或开箱')
    if name=='GridCore' and not p.get('commit'):
        import grid_core
        return dict(preview=True,task=name,target=p['id'],action='未发送输入',solved=False,collected=False,
                    stair_configured=(WORLD/'教堂北梯.npz').is_file(),last_phase=grid_core.record().get('phase'),
                    scope='从北侧石阶或内院定位金色方块，只校正水平方向，不抓取、解谜或开箱')
    if name=='GridLift' and not p.get('commit'):
        import grid_lift
        return dict(preview=True,task=name,target=p['id'],action='未发送输入',solved=False,collected=False,
                    key_configured=(WORLD/'升跃按键.npz').is_file(),last_phase=grid_lift.record().get('phase'),
                    scope='仅从装置旁升到上层，离开电网事件范围。不会解谜或开箱')
    if name=='WallClue' and not p.get('commit'):
        import wall_clue
        status=wall_clue.saved()
        return dict(preview=True,task=name,target=p['id'],action='未发送输入',solved=False,
                    can_start=progress().get(p['id']) not in ('已确认','操作待定','待核验'),
                    steps=['寻路到巷道','两帧核对墙面数字','回到箱前复核距离与提示'],
                    last_phase=status.get('phase'),scope='仅核实线索与箱前位置，不按 F')
    if name in ('Recover','RiverHunt'):
        import recover_pin as rp
        import field_runner
        try:rp.validate(at)
        except Stop:matched=False
        else:matched=True
        if name=='RiverHunt' and not p.get('commit'):
            from river_hunt import saved
            old=saved()
            return dict(preview=True,task=name,action='未发送输入',map_match=matched,
                        profile_present=field_runner.profile().is_file(),max_encounters=1,
                        resume=old.get('phase') if old.get('phase')!='done' else None,
                        steps=['图钉西侧直街','河岸东侧与北侧','核对战斗及掉落','原路回图钉复核角色'])
        if not p.get('commit'):
            return dict(preview=True,task=name,id=rp.ID,map_match=matched,
                        profile_present=field_runner.profile().is_file(),action='未发送输入',scope='仅临河区直街，确认一、二号位可用')
        check(matched,'缺少临河区图钉底图')
    if name=='ChestProof':
        from chest_run import audit
        return audit(at.db[p['id']],cancel)
    if name=='HuntProof':
        from wolf_hunt import review,Job
        ticket=p['ticket']
        d=Job(ticket).data
        expected=d.get('evidence')
        if not expected:
            from river_hunt import proof
            expected=proof(ticket)
        drops,frames=review(ticket,expected)
        return dict(ticket=ticket,read_only=True,linked=bool(expected and frames),frames=frames,drops=drops,
                    stage='结束' if drops else '待核验',result='仅回放，未更新任务或背包' if drops else '缺少可复核的材料记录')
    if name=='Team':
        levels=validate(p['levels']) if 'levels' in p else roster()
        if 'team' in p:return dict(teams=[p['team']],advice=manual(levels,p['team']))
        mode=p.get('mode',MODES[0]);core=p.get('core','不限')
        return dict(teams=plans(levels,mode,core),advice=explain(levels,mode,core))
    if name=='Map':
        f=get_json(WORLD/'上次定位.json') or {}
        x,y=p.get('x',f.get('x',0)),p.get('y',f.get('y',0))
        done=progress()
        hidden={i for i,s in done.items() if s=='已确认'} if p.get('hide_done') else ()
        rows=at.around(x,y,p.get('kind','全部'),p.get('zone','全部'),p.get('layer','surface'),hidden,p.get('query',''),p.get('route',False))
        from atlas_guide import terrain
        return dict(available=at.available,revision=WORLD.name,total=len(rows),points=[dict(id=m.id,z=m.z,terrain=terrain(at,m) if m.kind in ('宝箱','解谜') else None,name=m.name,x=m.x,y=m.y,zone=m.zone,layer=m.floor,
             code=m.code,note=m.note,walkable=m.walkable,can_gather=m.item=='material' and not m.uncertain,state=done.get(m.id,''),pin=m.pin,seq=m.seq) for m in rows[:p.get('limit',10)]])
    if name=='Prism':
        from prism_task import POINT,validate as validate_prism
        check(p.get('id')==POINT and POINT in at.db,'暂只支持 SP2998 的调查和登台')
        validate_prism(at.db[POINT])
        if p.get('commit'):
            check(progress().get(POINT) not in ('已确认','操作待定','待核验'),'已处理或待核验')
    if name in ('Puzzle','Safe'):
        from atlas_guide import details
        guide=details(at,at.db[p['id']],progress())
        if p.get('commit') is not True:
            data=dict(preview=True,task=name,action='未发送输入',puzzle=guide)
            if name=='Puzzle' and at.db[p['id']].item=='chest_safe':
                data['arrival_check']='任务距离至少两帧一致且无冲突，不超过 4 米，另需唯一保险箱提示。未按 F'
            if name=='Puzzle' and at.db[p['id']].item=='explore_grid':
                data['arrival_check']='连续两帧电网任务距离相同，且不超过 4 米。仅确认接近'
            if name=='Puzzle':data['max_encounters']=int(guide['can_walk'] and p.get('defend',False))
            if name=='Safe':
                guide.update(auto_solve=guide['can_walk'],action='实验性锁箱任务，缺少提示、转盘或奖励证据时停止' if guide['can_walk'] else '仅查图')
                data.update(experimental=True,steps=['后台寻路','核实唯一保险箱提示','逐位识别转盘','核对奖励'],can_start=guide['can_walk'])
            if name=='Safe' and p['id']=='SP2471':
                data['steps'][1:1]=['现场双帧核对墙面数字','返回箱前核实距离']
            upper=name=='Safe' and p['id']=='SP3259'
            if upper:
                import felix_route as fr
                ready=fr.calibrated()
                data.update(steps=['街道钩索','核实登台','翻窗','室内门洞','核实保险箱','逐位转盘','核对奖励'],
                    street_calibrated=ready,can_start=guide['can_walk'] and ready)
                guide.update(auto_solve=data['can_start'])
                if not ready:guide['action']='缺少本机街道标定，无法从街道自动登台'
            if name=='Safe':
                from safe_task import pending_reason
                reason=pending_reason()
                if reason:
                    data.update(can_start=False,blocked_reason=reason)
                    guide.update(auto_solve=False,action=reason)
            if guide['can_walk']:
                from chest_run import point,itinerary
                import chest_routes as paths
                last=get_json(WORLD/'上次定位.json') or {}
                x,y=last.get('x'),last.get('y')
                if type(x) in (int,float) and type(y) in (int,float) and 0<=x<6144 and 0<=y<4096:
                    f,m=point(x,y),at.db[p['id']]
                    if upper:
                        m=replace(m,x=fr.GUIDE[0],y=fr.GUIDE[1])
                        data['route_to']='街道起点'
                    d=f.distance(m)
                    path=itinerary(f,m,paths.failed()) if d<=720 else []
                    data['route']=dict(source='上次定位',at=last.get('at'),start=[x,y],distance=round(d,2),
                        within_range=d<=720,waypoints=[[q.x,q.y] for q in path])
            return data
    if name=='Prism' and p.get('commit') is not True:
        return dict(preview=True,task=name,action='未发送输入',target='SP2998',solved=False,
                    steps=['抵达地面喷泉','调查','转向并对准钩索','核验登台'],scope='仅登台，不投掷或开箱',
                    incoming_required=(WORLD/'光釜上层.npz').is_file(),resume=get_json(WORLD/'光釜进度.json'))
    if name=='Hunt' and p.get('commit') is not True:
        return dict(preview=True,task=name,action='未发送输入',target='喷泉附近狼人',max_encounters=1,
            steps=['沿街寻路','探查狼人','确认战斗','核实铁血爪牙'])
    if name=='GatherRoute' and not p.get('commit'):
        import material_route
        return dict(task=name,defend=p.get('defend',False),**material_route.preview(at,p['material'],p.get('count',3)))
    if name=='Gather' and not p.get('commit'):
        from material_trip import preview
        return dict(preview=True,task=name,**preview(at,p.get('id')))
    if name=='CollectAll':
        import collection
        plan=collection.snapshot(at,p.get('count',3),p.get('safes',False))
        if not p.get('commit'):
            return dict(preview=True,task=name,action='只读清单，未发送输入',**plan)
        if not control:raise PermissionError('此实例没有启用控制权限')
        if not plan['can_start']:
            return dict(stage='待核验' if plan['pending'] else '目标未达',
                        goal_met=False,result=plan['blocked_reason'],collection=plan)
    if name=='ChestRun' and p.get('commit') is not True:
        from chest_run import pool,FINAL,candidates,estimates,point
        done=progress()
        ids=p.get('ids',[])
        scope=[at.db[k] for k in ids] if ids else [m for m in at.db.values() if m.kind=='宝箱']
        safes=p.get('safes',False)
        available=pool(at,ids,safes)
        data=dict(preview=True,task=name,action='未发送输入',count=p.get('count',3),total=len(scope),supported=len(available),safes=sum(m.item=="chest_safe" for m in available),
                    excluded=len(scope)-len(available),unconfirmed=sum(done.get(m.id) not in FINAL for m in available))
        last=get_json(WORLD/'上次定位.json') or {}
        if isinstance(last,dict):
            x,y=last.get('x'),last.get('y')
            if type(x) in (int,float) and type(y) in (int,float) and 0<=x<6144 and 0<=y<4096:
                f=point(x,y)
                nearby=candidates(at,ids,done,f,safes)
                data['route']=dict(source='上次定位',at=last.get('at'),start=[x,y],
                    nearby=len(nearby),choices=estimates(at,nearby,done,f,ordered=bool(ids)))
        return data
    if name not in READ_ONLY:
        if p.get('commit') is not True:return dict(preview=True,task=name,target=p.get('id',p.get('character','')),action='未发送输入')
        if not control:raise PermissionError('此实例没有启用控制权限')
    if cancel.is_set():raise Stop('任务已取消')
    ident=p.get('id',p.get('character',''))
    args=[p['max_level']] if name=='Train' else p.get('via',[])
    if name=='Train' and p.get('allow_blue'):args.append(True)
    if name=='Puzzle' and p.get('defend'):args=[True]
    if name=='GatherRoute':args=[p['material'],p.get('count',3)]+([True] if p.get('defend') else [])
    if name=='CollectAll':args=[p.get('count',3),p.get('safes',False)]
    if name=='ChestRun':
        args=[p.get('count',3),p.get('ids',[])]
        if p.get('safes'):args.append(True)
    ticket,h=launch(TASKS[name],ident,args)
    try:
        stopping=False
        while win32event.WaitForSingleObject(h,160)==win32event.WAIT_TIMEOUT:
            if cancel.is_set() and not stopping:
                write_json(CANCEL,ticket)
                stopping=True
            # A progress sample can race the worker's atomic replacement on Windows.
            # Keep the process handle until it exits and require its final receipt.
            try:info=get_json(STATE) or {}
            except (PermissionError,FileNotFoundError):continue
            if info.get('ticket')==ticket:notify(info.get('result',''))
    finally:h.Close()
    data=get_json(STATE) or {}
    if data.get('ticket')!=ticket:raise Stop('任务未启动或已有其他任务在运行')
    if data.get('stage') not in UNFINISHED and data.get('stage')!='结束':
        raise Stop(data.get('result','任务停止'))
    if data['stage'] in UNFINISHED:data['goal_met']=False
    if name=='GatherRoute':
        import material_route
        info=get_json(WORLD/(material_route.FILE+'.json')) or {}
        if info.get('ticket')==ticket:data['gather_route']=info
        data['goal_met']=data['stage']=='结束' and material_route.complete(info,ticket)
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Gather':
        import material_trip
        obs=material_trip.saved()
        if obs.get('ticket')==ticket and obs.get('target')==ident:data['gather']=obs
        data['goal_met']=data['stage']=='结束' and material_trip.complete(obs,ident,ticket)
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='GridGrip':
        import grid_grip as grip
        d=grip.record()
        if d.get('ticket')==ticket:data['grip']=d
        verified=data['stage']=='结束' and grip.complete(d,ticket)
        data.update(gripped=verified,solved=False,collected=False,goal_met=verified)
        if not verified and data['stage']=='结束':data['stage']='目标未达'
    if name=='GridCanopy':
        import grid_canopy as canopy
        d=canopy.record()
        if d.get('ticket')==ticket:data['canopy']=d
        data.update(gripped=False,solved=False,collected=False,
                    goal_met=data['stage']=='结束' and canopy.complete(d,ticket))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='GridCore':
        import grid_core
        d=grid_core.record()
        if d.get('ticket')==ticket:data['core']=d
        data.update(gripped=False,solved=False,collected=False,
                    goal_met=data['stage']=='结束' and grid_core.complete(d,ticket))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='GridLift':
        import grid_lift
        d=grid_lift.record()
        if d.get('ticket')==ticket:data['lift']=d
        data.update(solved=False,collected=False,
                    goal_met=data['stage']=='结束' and grid_lift.complete(d,ticket))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='WallClue':
        import wall_clue
        latest=wall_clue.saved()
        if latest.get('ticket')==ticket:data['wall']=latest
        data.update(solved=False,interacted=False,
                    goal_met=data['stage']=='结束' and wall_clue.complete(latest,ticket))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Prism':
        obj=get_json(WORLD/'光釜进度.json') or {}
        reached=(data['stage']=='结束' and obj.get('stage')=='到达阳台' and obj.get('ticket')==ticket)
        data.update(goal_met=reached,solved=False,scope='仅登台')
        if obj.get('ticket')==ticket:data['prism']=obj
        if not reached and data['stage']=='结束':data['stage']='目标未达'
    if name=='Hunt':
        for key,file in [('hunt','寻怪材料.json'),('navigation','寻怪路线.json')]:
            obj=get_json(WORLD/file) or {}
            if obj.get('ticket')==ticket:data[key]=obj
        hunt=data.get('hunt',{})
        data['goal_met']=data['stage']=='结束' and hunt.get('phase')=='verified' and bool(hunt.get('drops'))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name in ('CollectAll','ChestRun'):
        results=get_json(WORLD/'宝箱巡查.json') or {}
        if results.get('ticket')==ticket:
            data['chests']=results
            if results.get('pending'):data['stage']='待核验'
            data['goal_met']=data['stage']=='结束' and results.get('phase')=='达到目标'
        else:data['goal_met']=False
        if name=='CollectAll':
            data['collection']=collection.snapshot(at,*args)
            if data['collection']['pending']:data.update(stage='待核验',goal_met=False)
            data['batch_complete']=bool(data['goal_met'] and collection.verified_batch(results,args[0]))
            data['goal_met']=(data['batch_complete'] and data['collection']['all_marked']
                              and data['collection']['reward_confirmed']==data['collection']['tracked'])
            if data['batch_complete'] and not data['goal_met']:
                data['result']='本批已结束，清单还剩 '+str(data['collection']['remaining'])+' 个点'
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Prism':
        from prism_task import POINT,validate as validate_prism
        check(p.get('id')==POINT and POINT in at.db,'暂只支持 SP2998 的调查和登台')
        validate_prism(at.db[POINT])
        if p.get('commit'):
            check(progress().get(POINT) not in ('已确认','操作待定','待核验'),'已处理或待核验')
    if name in ('Puzzle','Safe'):
        data['puzzle']=details(at,at.db[p['id']],progress())
        result=get_json(WORLD/'机关寻路.json') or {}
        if result.get('ticket')==ticket:data['navigation']=result
        if name=='Safe':
            data['experimental']=True
            latest=get_json(WORLD/'锁箱任务.json') or {}
            if latest.get('ticket')==ticket:data['safe']=latest
            data['goal_met']=data['stage']=='结束' and data.get('safe',{}).get('phase')=='奖励已核验'
            if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name in ('GateView','GateAim'):
        view=get_json(WORLD/'电门视角.json') or {}
        if view.get('ticket')==ticket:data['gate']=view
    if name=='RiverHunt':
        from river_hunt import saved
        river=saved()
        if river.get('launch')==ticket:data['river']=river
        data['goal_met']=(data['stage']=='结束' and river.get('launch')==ticket and
            river.get('phase')=='done' and river.get('result')=='verified' and
            river.get('pin_verified') is True and bool(river.get('drops')))
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Recover':
        obj=get_json(WORLD/'图钉恢复.json') or {}
        if obj.get('ticket')==ticket:data['recovery']=obj
        data['goal_met']=data['stage']=='结束' and data.get('recovery',{}).get('stage')=='可用'
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Walk' and not args and ident.startswith('SP'):
        obj=get_json(WORLD/'地面走位.json') or {}
        if obj.get('ticket')==ticket and obj.get('target')==ident:data['navigation']=obj
        data.update(interacted=False,collected=False,goal_met=data['stage']=='结束'
                    and data.get('navigation',{}).get('phase')=='到附近')
        if not data['goal_met'] and data['stage']=='结束':data['stage']='目标未达'
    if name=='Locate':data['fix']=get_json(WORLD/'上次定位.json')
    return data

class Asst:
    def __init__(self,callback=None,*,control=False):
        self.at=Atlas()
        self.callback=callback
        self.control=control is True
        self.lock=threading.RLock()
        self.cancel=threading.Event()
        self.seq=0
        self.active=False
        self.jobs={}
        self.thread=None
    @staticmethod
    def get_version():return VERSION
    def connect(self):return game().state=='ready'
    def append_task(self,type_name,params=None):
        p=copy.deepcopy({} if params is None else params)
        prepare(self.at,type_name,p)
        with self.lock:
            if self.active:raise RuntimeError('请等待本轮任务结束')
            if len(self.jobs)>=128:
                self.jobs={i:j for i,j in self.jobs.items() if j['state']=='queued'}
            check(len(self.jobs)<128,'队列已满')
            self.seq+=1
            self.jobs[self.seq]=dict(id=self.seq,task=type_name,params=p,state='queued')
            return self.seq
    def set_task_params(self,task_id,params):
        with self.lock:
            j=self.jobs.get(task_id)
            if not j or self.active or j['state']!='queued':return False
            prepare(self.at,j['task'],params)
            j['params']=copy.deepcopy(params)
            return True
    def start(self):
        with self.lock:
            order=[j['id'] for j in self.jobs.values() if j['state']=='queued']
            if self.active or not order:return False
            self.cancel.clear()
            self.active=True
            self.thread=threading.Thread(target=self._work,args=(order,),daemon=False)
            self.thread.start()
            return True
    def stop(self):
        with self.lock:
            self.cancel.set()
            for j in self.jobs.values():
                if j['state']=='queued':j['state']='cancelled'
            return True
    def running(self):
        with self.lock:return self.active
    def wait(self,timeout=None):
        t=self.thread
        if t and t!=threading.current_thread():t.join(timeout)
        return not self.running()
    def result(self,i):
        with self.lock:
            if type(i)!=int or i not in self.jobs:raise ValueError('任务编号不存在')
            return copy.deepcopy(self.jobs[i])
    def status(self):
        with self.lock:return dict(running=self.active,jobs=[{k:v for k,v in j.items() if k in ('id','task','state','message')} for j in self.jobs.values()])
    def _work(self,ids):
        try:
            for i in ids:
                with self.lock:
                    if self.cancel.is_set():break
                    j=self.jobs[i]
                    j['state']='running'
                def notify(msg):
                    with self.lock:j['message']=msg[:180]
                try:
                    data=process(self.at,j['task'],j['params'],self.cancel,self.control,notify)
                    with self.lock:
                        state=UNFINISHED.get(data.get('stage'),'done')
                        if self.cancel.is_set() and state!='pending_review':state='cancelled'
                        j.update(result=data,state=state)
                        if state=='done' and data.get('stage')=='结束' and isinstance(data.get('result'),str):
                            j['message']=data['result'][:196]
                        if state in UNFINISHED.values():
                            j['message']=data.get('result',data['stage'])[:196]
                            self.cancel.set()
                except Exception as e:
                    with self.lock:
                        j.update(state='cancelled' if self.cancel.is_set() else 'failed',message=str(e)[:196])
                        self.cancel.set()
                if self.callback:
                    try:self.callback(self.result(i))
                    except Exception:pass
        finally:
            with self.lock:
                for i in ids:
                    if self.jobs[i]['state']=='queued':self.jobs[i]['state']='cancelled'
                self.active=False
