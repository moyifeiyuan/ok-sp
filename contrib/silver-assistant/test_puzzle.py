"""Exercise routes, in-game riddle lookup and dry-run permissions without sending inputs."""
import json,math,threading
from test_map_fixture import MapCase
from unittest.mock import patch,MagicMock
from atlas_store import mark,progress,write_json,SIMPLE
from atlas_guide import details,explain,is_puzzle,terrain,pending_gate,bearings,sort_penalty
from client import Stop
from vision import Word
from silver_api import prepare,process
import chest_run as cr
import chest_routes as nav

class PuzzleTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=self.at.db['BX0103']
        self.c=MagicMock()
    def preview(self,k):
        return process(self.at,'Puzzle',{'id':k},threading.Event(),False,None)
    def test_coverage(self):
        data=[details(self.at,p,{}) for p in self.at.db.values() if is_puzzle(p)]
        self.assertEqual(len(data),7)
        self.assertEqual(sum(d['can_walk'] for d in data),6)
        self.assertEqual(sum(d['can_try_liquid'] for d in data),2)
        self.assertEqual(sum(bool(d['code']) for d in data),1)
        self.assertEqual(sum(d['method']=='撬锁提示' for d in data),1)
        self.assertFalse(any(d['auto_solve'] for d in data))
    def test_reference_vs_proximity(self):
        door=self.preview('GT0002')['puzzle']
        self.assertFalse(door['can_walk'])
        self.assertEqual(door['references'],['BX0201'])
        near=self.preview('GT0001')['puzzle']
        self.assertIn('BX0104',near['nearby_chests'])
        self.assertFalse(near['references'])
        self.assertIn('关联未确认',explain(self.at,self.at.db['BX0104'],{}))
    def test_code_never_guessed(self):
        with patch('silver_api.launch') as go,patch('urllib.request.urlopen') as network:
            self.assertEqual(self.preview('LK0001')['puzzle']['code'],'0027')
            self.assertIsNone(self.preview('LK0002')['puzzle']['code'])
            self.assertIsNone(self.preview('LK0003')['puzzle']['code'])
            self.assertTrue(self.preview('LK0001')['preview'])
            go.assert_not_called()
            network.assert_not_called()
    def test_validation(self):
        for value in ['BX0101','../LK0001',False,None,{},'ZZ0000']:
            with self.assertRaises(ValueError):self.preview(value)
        with self.assertRaises(ValueError):prepare(self.at,'Puzzle',dict(id='GT0002',commit=True))
        with self.assertRaises(ValueError):prepare(self.at,'Puzzle',dict(id='LK0001',solve=True))
        with self.assertRaises(PermissionError):process(self.at,'Puzzle',dict(id='LK0001',commit=True),threading.Event(),False,None)
        for state in ('已确认','操作待定','待核验'):
            mark('GT0001',state)
            res=self.preview('GT0001')['puzzle']
            self.assertFalse(res['can_walk'] or res['can_try_liquid'])
            with self.assertRaises(ValueError):prepare(self.at,'Puzzle',dict(id='GT0001',commit=True))
    def test_preview_reverse_stairs(self):
        write_json(self.world/'上次定位.json',{'x':3287.26,'y':615.25,'at':1})
        with patch('silver_api.launch') as launch:
            line=self.preview('CU0001')['route']['waypoints']
            self.assertIn([3304,739],line)
            self.assertLess(line.index([3304,739]),line.index([3328,741]))
            self.assertEqual(line[-1],[3456,640])
            launch.assert_not_called()
        write_json(self.world/'上次定位.json',{'x':0,'y':0})
        self.assertFalse(self.preview('CU0001')['route']['waypoints'])
    def test_no_cross_floor(self):
        h=terrain(self.at,self.at.db['GT0002'])
        self.assertEqual(h['similar_heights'],[])
        for p in self.at.db.values():
            if p.walkable and p.item in SIMPLE:
                h=terrain(self.at,p)
                self.assertTrue(all(self.at.db[i].floor==p.floor and abs(d)<=180 for i,d in h['similar_heights']))
    def test_entrance_from_west(self):
        m=self.m
        h=terrain(self.at,m)
        self.assertIn(['WH0101',-1],h['similar_heights'])
        self.assertIn(['UP0101',495],h['other_heights'])
        f=cr.point(403,349)
        line,source=nav.alternate(f,m,[431,350],bearings(self.at,m,h),[])
        self.assertEqual(source,'WH0101')
        self.assertEqual(line[-1],m)
        self.assertLess(min(p.x for p in line),m.x-30)
        self.assertEqual(nav.alternate(f,m,None,[],[]),([],''))
        self.assertEqual(nav.alternate(f,m,[431,350],[],[{'x':m.x,'y':m.y}]),([],''))
    def test_avoid_gate(self):
        m=self.at.db['BX0104']
        h=terrain(self.at,m)
        self.assertEqual(pending_gate(h,{}),'GT0001')
        self.assertGreater(sort_penalty(self.at,m,{}),sort_penalty(self.at,m,{'GT0001':'已确认'}))
        with self.assertRaisesRegex(cr.Blocked,'GT0001'):
            cr.retry_entrance(self.c,self.at,m,cr.point(m.x,m.y),{'terrain':h})
        self.c.walk.assert_not_called()
    def test_alternative_bound(self):
        d={'terrain':terrain(self.at,self.m),'approach':[431,350],'target_reroutes':1,'reroutes':1}
        f=cr.point(403,349)
        with patch.object(cr,'exploring',return_value=True),patch.object(cr,'words',return_value=[]),patch.object(cr,'position',return_value=f),patch.object(cr,'follow',return_value=f) as move:
            cr.retry_entrance(self.c,self.at,self.m,f,d)
            self.assertEqual(d['reroutes'],2)
            self.assertEqual(d['alternate'],'WH0101')
            with self.assertRaises(cr.Blocked):cr.retry_entrance(self.c,self.at,self.m,f,d)
            move.assert_called_once()
        self.c.tap.assert_not_called()
    def test_alternative_refuses_dialog(self):
        d={'terrain':terrain(self.at,self.m),'approach':[431,350]}
        f=cr.point(403,349)
        with patch.object(cr,'exploring',return_value=True),patch.object(cr,'words',return_value=[Word('交谈',992,578)]):
            with self.assertRaises(cr.Blocked):cr.retry_entrance(self.c,self.at,self.m,f,d)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()
    def test_encounter_during_approach(self):
        with patch.object(cr,'exploring',return_value=False),patch.object(cr,'hud',return_value=True),patch.object(cr,'combat') as attack:
            with self.assertRaisesRegex(Stop,'遇敌'):cr.position(self.c,walk_only=True)
            attack.assert_not_called()
        self.c.tap.assert_not_called()
    def test_defend_preview(self):
        for value in [1,0,'true',[],None]:
            with self.assertRaises(ValueError):prepare(self.at,'Puzzle',dict(id='GT0001',defend=value))
        with self.assertRaises(ValueError):prepare(self.at,'Safe',dict(id='LK0001',defend=True))
        self.assertEqual(self.preview('GT0001')['max_encounters'],0)
        with patch('silver_api.launch') as start:
            p={'id':'GT0001','defend':True}
            self.assertEqual(process(self.at,'Puzzle',p,threading.Event(),False,None)['max_encounters'],1)
            with self.assertRaises(PermissionError):process(self.at,'Puzzle',dict(p,commit=True),threading.Event(),False,None)
            start.assert_not_called()
    def test_defend_only_after_real_encounter(self):
        m=self.at.db['GT0001']
        f=cr.point(m.x-30,m.y)
        with patch.object(cr,'position',return_value=f),patch.object(cr,'travel',side_effect=cr.Encounter('遇敌')),patch.object(cr,'combat') as fight:
            with self.assertRaises(cr.Encounter):cr.approach_puzzle(self.c,self.at,m,'one')
            with patch.object(cr,'exploring',return_value=False),patch.object(cr,'hud',side_effect=[True,False]):
                with self.assertRaisesRegex(Stop,'连续'):cr.approach_puzzle(self.c,self.at,m,'two',defend=True)
            fight.assert_not_called()
        self.c.tap.assert_not_called()
    @patch('field_runner.ready',return_value=True)
    @patch('chest_run.hud',return_value=True)
    @patch('chest_run.exploring',return_value=False)
    def test_defend_relocates(self,scene,hud,ready):
        m=self.at.db['GT0001']
        f,g,h=[cr.point(m.x-k,m.y) for k in (34,17,15)]
        with patch.object(cr,'position',side_effect=[f,g,h]),patch.object(cr,'travel',side_effect=[cr.Encounter('遇敌'),cr.point(m.x,m.y)]) as walk,patch.object(cr,'combat') as fight:
            cr.approach_puzzle(self.c,self.at,m,'one',defend=True)
            fight.assert_called_once_with(self.c,strict=True)
            self.assertEqual(walk.call_args.args[2],h)
            self.assertEqual(walk.call_args.args[3]['defense']['state'],'已回到探索')
        self.assertEqual(progress()[m.id],'到附近')
        self.c.tap.assert_not_called()
    @patch('field_runner.ready',return_value=False)
    @patch('chest_run.hud',return_value=True)
    @patch('chest_run.exploring',return_value=False)
    def test_defend_never_repeats(self,scene,hud,ready):
        m=self.at.db['GT0001']
        f=cr.point(m.x-33,m.y)
        def fight(c,strict=False):
            data=json.loads((self.world/'机关寻路.json').read_text('utf8'))
            self.assertEqual(data['defense']['state'],'接战中')
            raise Stop('F9')
        with patch.object(cr,'position',return_value=f),patch.object(cr,'travel',side_effect=cr.Encounter('遇敌')),patch.object(cr,'combat',side_effect=fight) as combat:
            with self.assertRaisesRegex(Stop,'F9'):cr.approach_puzzle(self.c,self.at,m,'old',defend=True)
            with self.assertRaises(cr.Encounter):cr.approach_puzzle(self.c,self.at,m,'new',defend=True)
            combat.assert_called_once()
        self.assertFalse(progress())
    def test_defend_stops_on_jump(self):
        m=self.at.db['GT0001']
        with patch('field_runner.ready') as ready:
            with self.assertRaisesRegex(Stop,'定位跳变'):
                cr.after_defense(self.c,{'defense':{'from':[m.x-70,m.y]}},m,cr.point(m.x,m.y))
            ready.assert_not_called()
    def test_strict_combat_rechecks_each_press(self):
        with patch.object(cr,'exploring',return_value=False),patch.object(cr,'hud',side_effect=[True]+[False]*11),patch.object(cr,'attack') as attack:
            with self.assertRaisesRegex(Stop,'战斗画面'):cr.combat(self.c,strict=True)
            attack.assert_called_once()
    def test_out_of_range(self):
        with patch.object(cr,'position',return_value=cr.point(1800,81)):
            with self.assertRaisesRegex(Stop,'720'):cr.approach_puzzle(self.c,self.at,self.at.db['GT0001'],'walk')
        self.c.walk.assert_not_called()
        self.assertFalse(progress())
    def test_puzzle_resume(self):
        m=self.at.db['CU0001']
        f=cr.point(3287,615)
        with patch.object(cr,'position',return_value=f),patch.object(cr,'travel',side_effect=Stop('F9')):
            with self.assertRaisesRegex(Stop,'F9'):cr.approach_puzzle(self.c,self.at,m,'old')
        self.assertFalse(progress())
        d=json.loads((self.world/'机关寻路.json').read_text('utf8'))
        self.assertEqual(d['phase'],'寻路')
        d['target_reroutes']=1
        write_json(self.world/'机关寻路.json',d)
        with patch.object(cr,'position',return_value=f),patch.object(cr,'travel',return_value=cr.point(m.x,m.y)) as t:
            cr.approach_puzzle(self.c,self.at,m,'new')
            self.assertEqual(t.call_args.args[3]['target_reroutes'],1)
            self.assertEqual(t.call_args.args[3]['ticket'],'new')
    def test_rehearsal(self):
        # Use measured coordinates and camera orientation. Model a flat obstacle-free floor only.
        from atlas_cv import Fix
        m=self.at.db['CU0001']
        here=Fix(3287.26,615.25,-119.32,1.37,23,.34)
        def walk(key,seconds):
            nonlocal here
            i=['D','SD','S','SA','A','WA','W','WD'].index(key)
            a=i*math.pi/4+math.radians(here.angle)
            here=Fix(here.x+18*seconds*math.cos(a),here.y+18*seconds*math.sin(a),here.angle,1.37,23,.34)
        self.c.walk.side_effect=walk
        write_json(cr.STATE,{'pending':'example'})
        with patch.object(cr,'position',side_effect=lambda *a,**k:here):
            cr.approach_puzzle(self.c,self.at,m,'rehearsal')
        self.assertEqual(json.loads(cr.STATE.read_text('utf8')),{'pending':'example'})
        self.assertGreater(self.c.walk.call_count,5)
        self.c.tap.assert_not_called()
        self.c.button.assert_not_called()
        self.assertEqual(progress(),{'CU0001':'到附近'})
        self.assertLess(here.distance(m),6)

    def test_alternative_restart(self):
        f=cr.point(403,349)
        r=dict(target=self.m.id,remaining_side=[[370,348],[353,366],[388,340],[400,350]])
        with patch.object(cr,'itinerary') as plan,patch.object(cr,'follow',return_value=f) as walk:
            cr.travel(self.c,self.m,f,r)
            plan.assert_not_called()
            self.assertEqual(walk.call_args.args[-1][0],cr.point(370,348))
            self.assertFalse(cr.continuing_side(r,cr.point(270,230),self.m,[]))
            self.assertFalse(cr.continuing_side(r,f,self.m,[dict(x=370,y=348)]))
            self.assertFalse(cr.continuing_side(r,f,self.at.db['BX0102'],[]))
            r['remaining_side']=[[-50,900],[400,350]]
            self.assertFalse(cr.continuing_side(r,f,self.m,[]))
    def test_puzzle_ui(self):
        self.prepare_ui()
        import atlas_ui as ui
        r=ui.tk.Tk()
        r.withdraw()
        try:
            with patch('atlas_ui.messagebox.showinfo') as show,patch('atlas_ui.launch') as launch:
                a=ui.App(r)
                a.selected=self.at.db['LK0001']
                a.guide()
                self.assertIn('0027',show.call_args.args[1])
                launch.assert_not_called()
                a.selected=self.at.db['GT0002']
                with self.assertRaises(Stop):a.run('puzzle')
                a.selected=self.at.db['CU0001']
                a.path=[]
                with patch.object(a,'poll'):a.run('puzzle')
                launch.assert_called_once_with('puzzle','CU0001',[])
        finally:r.destroy()

class GridArrivalTests(MapCase):
    def setUp(self):
        super().setUp()
        self.exit_notice=self.enterContext(patch.object(cr,'grid_departure',return_value=False))
        from dataclasses import replace
        self.m=replace(self.at.db['GT0002'],id='GR0001',floor='surface')
        self.at.db[self.m.id]=self.m
        self.c=MagicMock()
        self.f=cr.Fix(self.m.x+2,self.m.y,0,1.36,24,.3)

    @staticmethod
    def lines(distance='6m'):
        return [Word('关闭故障电网',169,423,.85),Word('使用液银操控，将电激核心搬运到指',272,464,.92),
                Word(distance,109,522,.65),Word('按下重置',169,553,.72)]

    def test_departure_vetoes_stale_grid(self):
        self.exit_notice.side_effect=[False,True]
        with patch.object(cr,'exploring',return_value=True),patch.object(cr,'words',side_effect=[self.lines('3m'),[]]):
            with self.assertRaisesRegex(Stop,'离开突发事件区域'):cr.grid_arrival(self.c,self.f,self.m)
        self.c.tap.assert_not_called()

    def test_grid_distance(self):
        def read(seq):return cr.grid_distance(cr.Page(seq))
        self.assertEqual(read(self.lines()+[Word('132m',650,430)]),6)
        self.assertEqual(read(self.lines('0m')),0)
        for text in ('O6m','06m','6M','65','3.1m','999m','1m2'):
            self.assertIsNone(read(self.lines(text)))
        for i in range(4):
            seq=self.lines()
            seq.pop(i)
            self.assertIsNone(read(seq))
        self.assertIsNone(read(self.lines()+[Word('1m',117,515)]))
        with self.assertRaises(Stop):read(self.lines()+[Word('支付',175,554)])

    def test_scaffold_masks_the_comma_but_not_the_verb(self):
        row=self.lines('5m')
        row[1:2]=[Word('使用液银操控',163,464,.85),Word('将电激核心搬运到指',348,463,.88)]
        self.assertEqual(cr.grid_distance(cr.Page(row)),5)
        for s,x in [('使用液银操控',135),('使用液银操控别处',163),('使用其他操控',163)]:
            row[1]=Word(s,x,464,.9)
            self.assertIsNone(cr.grid_distance(cr.Page(row)))

    def test_church_gate_enters_from_south_and_keeps_custom_route(self):
        from dataclasses import replace
        grid=replace(self.m,id='SP2283',x=4968,y=612.8)
        a=cr.point(4996.23,618.35)
        b=cr.point(4974.47,612.42)
        for f in [a,b,cr.point(5110,702)]:
            line=cr.itinerary(f,grid,[])
            self.assertEqual([(q.x,q.y) for q in line[-2:]],[(4980,630),(4968,612.8)])
        self.assertEqual(cr.route(cr.point(4969,616),grid),[grid])
        self.assertFalse(cr.church_grid(a,replace(grid,id='SP2284')))
        write_json(self.world/'途经点'/'SP2283.json',[[4982,633]])
        self.assertEqual(cr.route(a,grid)[0].x,4982)

    def test_rail_at_six_pixels_hands_off_to_real_grid_objective(self):
        f=cr.Fix(self.m.x+6.48,self.m.y,0,1.37,28,.39)
        for title,expected in [('关闭故障电网<','到附近'),('关闭故障电网?','距离未核实')]:
            rows=self.lines('3m')
            rows[0]=Word(title,176,423,.8)
            rows[2]=Word('3m',109,522,.59)
            rows.append(Word('551m',525,433,.72))
            tile=[Word('3m',109,522,.66)]
            with patch.object(cr,'position',return_value=f),patch.object(cr,'exploring',return_value=True), \
                    patch.object(cr,'words',side_effect=[rows,tile,rows,tile]):
                cr.approach_puzzle(self.c,self.at,self.m,'rail')
            state=json.loads((self.world/'机关寻路.json').read_text('utf8'))
            self.assertEqual(state['phase'],expected)
            self.assertEqual(state['steps'],0)
            self.assertFalse(state['grid']['solved'])
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()
        self.c.button.assert_not_called()

    def test_two_frames_and_floor(self):
        from atlas_job import outcome
        for a,b,phase,ok in [('4m','4m','到附近',True),('6m','6m','复核楼层',False),
                              ('3m','6m','距离未核实',False),('O','O','距离未核实',False)]:
            with self.subTest(a=a,b=b),patch.object(cr,'position',return_value=self.f),patch.object(
                    cr,'travel',return_value=self.f),patch.object(cr,'exploring',return_value=True),patch.object(
                    cr,'words',side_effect=[self.lines(a),[],self.lines(b),[]]):
                cr.approach_puzzle(self.c,self.at,self.m,'go')
                state=json.loads((self.world/'机关寻路.json').read_text('utf8'))
                self.assertEqual(state['phase'],phase)
                self.assertFalse(state['grid']['solved'])
                self.assertEqual(progress()[self.m.id],'到附近' if ok else '受阻')
                self.assertEqual(outcome('puzzle',self.m.id,'go'),'结束' if ok else '目标未达')
                self.assertEqual(outcome('puzzle','GT0001','other'),'结束')
        self.c.tap.assert_not_called()
        self.c.button.assert_not_called()

    def test_changed_position_or_scene(self):
        with patch.object(cr,'exploring',return_value=False):
            with self.assertRaises(Stop):cr.grid_arrival(self.c,self.f,self.m)
        with patch.object(cr,'position',return_value=cr.point(152,158)),patch.object(
                cr,'exploring',return_value=True),patch.object(cr,'words',side_effect=[self.lines('1m'),[],self.lines('1m'),[]]):
            with self.assertRaises(Stop):cr.grid_arrival(self.c,self.f,self.m)
        self.assertFalse(progress())

    def test_grid_preview(self):
        with patch('silver_api.launch') as start:
            data=process(self.at,'Puzzle',dict(id=self.m.id),threading.Event(),False,None)
            self.assertIn('4 米',data['arrival_check'])
            self.assertFalse(data['puzzle']['auto_solve'])
            start.assert_not_called()

    def test_saved_grid_local_detour(self):
        f=cr.point(23,130)
        write_json(self.world/'途经点'/(self.m.id+'.json'),[[25,130],[80,130],[104,145]])
        obstacle=[{'x':54,'y':130,'radius':8}]
        def bend(a,b,blocks):return [cr.point(54,108),b]
        with patch.object(nav,'plan',side_effect=bend) as plan:
            route=cr.itinerary(f,self.m,obstacle)
            self.assertEqual(plan.call_count,1)
            self.assertEqual([nav.xy(p) for p in route],[(25,130),(54,108),(80,130),(104,145),(120,135)])
            self.assertFalse(nav.obstructed(f,route,obstacle))
            rest=cr.grid_retry(cr.point(34,126),self.m,route,route[1],obstacle)
            self.assertEqual(rest,route[1:])
        with patch.object(nav,'plan',return_value=[]):
            self.assertEqual(cr.itinerary(f,self.m,obstacle),[])
        with patch.object(nav,'plan',side_effect=lambda a,b,blocks:[cr.point(48,5),b]):
            self.assertEqual(cr.itinerary(f,self.m,obstacle),[])

    def test_grid_retry_keeps_stairs(self):
        from dataclasses import replace
        f=cr.point(23,130)
        start,stairs=replace(self.m,x=25),replace(self.m,x=90)
        line=[start,stairs,self.m]
        p=cr.point(32,130)
        report={'mode':'puzzle','target':self.m.id}
        with patch.object(cr,'itinerary',return_value=line),patch.object(cr,'follow',
                side_effect=[cr.Collision(p,stairs,'墙'),self.f]) as walk,patch.object(nav,'failed',return_value=[]),patch.object(
                nav,'remember_wall',return_value=[{'x':54,'y':130,'radius':8}]),patch.object(
                nav,'plan',side_effect=lambda a,b,blocks:[cr.point(55,106),b]):
            self.assertEqual(cr.travel(self.c,self.m,f,report),self.f)
            self.assertEqual(walk.call_args.args[-1],[cr.point(55,106),stairs,self.m])
            self.assertEqual(report['reroutes'],1)

    def test_split_description_and_conflicts(self):
        def read(a,b):
            with patch.object(cr,'position',return_value=self.f),patch.object(cr,'exploring',return_value=True),patch.object(
                    cr,'words',side_effect=[a,b,a,b]):
                return cr.grid_arrival(self.c,self.f,self.m)[1]
        full=self.lines()
        full[1:2]=[Word('使用液银操控，',177,464),Word('将电激核心搬运到指',347,464)]
        self.assertEqual(read(full,[])['meters'],6)
        self.assertIsNone(read(full,[Word('1m',109,522)])['meters'])
        full[3]=Word('6m',109,522,.57)
        self.assertEqual(read(full,[full[3]])['status'],'复核楼层')
        full[3]=Word('2m',109,522,.57)
        self.assertEqual(read(full,[full[3]])['status'],'距离未核实')
        full[2]=Word('将电激核心搬运到指',347,476)
        self.assertIsNone(read(full,[Word('2m',109,522)])['meters'])
