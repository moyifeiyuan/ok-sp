"""Offline fixture for the same ChestRun, CollectAll and optional hook state machine."""
from dataclasses import replace
from unittest.mock import Mock,patch
import threading
import math
import json
import numpy as np

import atlas_store as st
import chest_run as ch
import chest_hook as bridge
import hook_step as hs
import silver_api as api
import collection
from client import Stop
from test_map_fixture import MapCase
from test_landmark_resume import synthetic


def tile():
    return dict(origin=[286,205],pitch=.5,target=[300,205,100],landing=[286,205,100],
                cells=[[x,y,10000,int(20<=x<=24)] for x in range(-12,26) for y in range(-11,12)])


class LandingChecks(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['BX0101'],unlock_marker=False)
        self.at.db[self.m.id]=self.m
        self.leg={'setup':'123','aim':[282,205,120],'landing':[286,205,100]}
        self.row=tile()
        self.s=hs.Surface(self.row)
        self.start=hs.Fix(265,205,90,1.36,30,.25)
        self.f=replace(self.start,x=286)
        self.c=Mock(pid=123,hwnd=456)
        self.c.grab.side_effect=lambda :self.frame()
        self.id=0
        self.d=dict(ticket='first',hooks=True,goal=1,ids=[self.m.id],safes=False,phase='寻路',target=self.m.id,
                    uncertain=[],opened=[],skipped={},reroutes=0)
        self.surf={'123':(self.leg,self.row)}
        self.enterContext(patch.object(st,'REV','fixture'))
        self.enterContext(patch.object(hs,'maps',side_effect=lambda m:self.surf if m==self.m else {}))

    def frame(self):
        self.id+=1
        a=np.zeros((1080,1920,3),np.uint8)
        a[115,90]=self.id%255
        return a

    def test_corner_and_tall_steps_not_crossed(self):
        for heights in [[],[[9,y,12500,0] for y in range(-11,12)]]:
            chart=tile()
            chart['cells']=[v for v in chart['cells'] if v[0]!=9]+heights
            s=hs.Surface(chart)
            self.assertFalse(s.safe(286,205))
            self.assertIsNone(s.step(self.f))
            self.assertFalse(s.segment(self.f,297,205))
        self.assertIsNone(self.s.step(self.f,blocks=[dict(x=286.5,y=205,radius=5)]))
        self.assertTrue(bridge.can_finish(self.s,self.leg,90,[]))
        self.assertTrue(self.s.fine)
        self.assertFalse(bridge.can_finish(self.s,self.leg,90,[dict(x=291,y=205,radius=6)]))

    def test_permission_preview_and_ledger(self):
        for task in ('ChestRun','CollectAll'):
            def call(p):return api.process(self.at,task,p,threading.Event(),False,None)
            with patch.object(api,'launch') as launch:
                self.assertRaises(ValueError,call,dict(hooks=1))
                self.assertNotIn('hook_candidates',call({}))
                info=call(dict(hooks=True))['hook_candidates']
                self.assertEqual(info['routes'],{self.m.id:['123']})
                self.assertFalse(info['inputs'] or info['verified'])
                self.assertRaises(PermissionError,call,dict(hooks=True,commit=True))
                launch.assert_not_called()
        st.mark('BX0104','待核验')
        with patch.object(api,'launch') as launch:
            self.assertRaises(Stop,api.process,self.at,'ChestRun',dict(hooks=True,commit=True),threading.Event(),True,None)
            launch.assert_not_called()
        self.assertFalse(ch.STATE.exists())
        self.assertEqual(st.progress(),{'BX0104':'待核验'})

    def test_refresh_required_and_two_distinct_fixes(self):
        with patch.object(bridge,'locator') as loc:
            loc.return_value.fix.return_value=self.start
            a=self.frame()
            self.c.grab.side_effect=[a,a]
            self.assertRaises(Stop,bridge.pair,self.c)
            self.c.grab.side_effect=[a,self.frame()]
            loc.return_value.fix.side_effect=[self.f,replace(self.f,x=self.f.x+.9)]
            self.assertRaises(Stop,bridge.pair,self.c)
            self.c.tap.assert_not_called()

    def test_transition_needs_new_view_consistent_landing_and_lost_prompt(self):
        with patch('prism_task.profile',return_value={}),patch('prism_task.with_key',return_value={}), \
             patch('prism_task.hook_at',return_value=None) as icon,patch.object(bridge,'describe',side_effect=synthetic):
            def land(p,q,seed=2):bridge.land(self.s,self.leg,self.start,1,seed,seed,p,q)
            land(self.f,self.f)
            self.assertRaises(Stop,land,self.f,self.f,1)
            for bad in (dict(x=290),dict(y=230),dict(angle=108),dict(count=8)):
                self.assertRaises(Stop,land,self.f,replace(self.f,**bad))
            icon.return_value=(400,150)
            self.assertRaises(Stop,land,self.f,self.f)

    def test_protected_resume_needs_setup_age_and_same_view(self):
        self.d['hook_leg']=dict(target=self.m.id,setup='123',source='first',steps=0,stalled=[],digest=hs._DIGEST)
        with patch('landmark_memory.describe',side_effect=synthetic),patch.object(bridge,'pair') as pair:
            bridge.stage(self.c,self.m,self.d,self.s,self.f,10)
            state=json.loads(ch.STATE.read_text('utf8'))
            pair.return_value=(10,10,self.f,self.f)
            self.assertEqual(bridge.restore(self.c,self.m,state,self.s)[0],self.f)
            pair.return_value=(11,11,self.f,self.f)
            self.assertRaises(Stop,bridge.restore,self.c,self.m,state,self.s)
            pair.return_value=(10,10,self.f,self.f)
            state['hook_leg']['setup']='456'
            self.assertRaises(Stop,bridge.restore,self.c,self.m,state,self.s)
            state['hook_leg']['setup']='123'
            state['hook_leg']['memory']['stamp']-=305
            self.assertRaises(Stop,bridge.restore,self.c,self.m,state,self.s)
            self.c.tap.assert_not_called()
            self.c.walk.assert_not_called()

    def simulate(self):
        self.pose=self.start
        self.keys=[]
        def tap(key,*a):
            self.keys.append(key)
            self.assertEqual(collection.load('宝箱巡查')['hook_leg']['stage'],'issued' if len(self.keys)==1 else 'near')
            if len(self.keys)==1:self.pose=self.f
        def walk(key,seconds):
            self.assertEqual(len(self.keys),1)
            r=math.radians(self.pose.angle+45*hs.KEYS.index(key))
            n=.32+15*seconds
            self.pose=replace(self.pose,x=self.pose.x+math.cos(r)*n,y=self.pose.y+math.sin(r)*n)
        self.c.tap.side_effect=tap
        self.c.walk.side_effect=walk
        def stub(name,value):return self.enterContext(patch(name,return_value=value))
        self.enterContext(patch.object(ch,'position',side_effect=lambda *a,**kw:self.pose))
        self.enterContext(patch.object(bridge,'pair',side_effect=lambda c:(self.frame(),self.frame(),self.pose,self.pose)))
        loc=stub('chest_hook.locator',Mock())
        loc.return_value.fix.side_effect=lambda a:self.pose
        stub('field_runner.ready',False)
        stub('field_runner.profile',Mock(is_file=lambda:True))
        stub('prism_task.profile',{})
        stub('prism_task.with_key',{})
        stub('prism_task.hook_at',(930,151))
        stub('vision.same_spot',True)
        stub('chest_hook.unopposed',True)
        stub('hook_map.observe',dict(suggested_setup='123',center=[961,220]))
        stub('chest_hook.land',None)
        stub('chest_run.exploring',True)
        stub('chest_run.check_gate',None)
        stub('chest_run.opening',True)
        stub('chest_run.proof',dict(晶体=5,盎司=1000))
        stub('chest_run.read_prompt',None)
        stub('chest_run.itinerary',[self.m])
        stub('chest_run.remembered',(None,[]))
        self.enterContext(patch('landmark_memory.describe',side_effect=lambda a:synthetic(4)))

    def run_one(self):
        return ch.collect(self.c,self.at,1,[self.m.id],'first',hooks=True)

    def test_from_latch_to_one_verified_receipt(self):
        self.simulate()
        self.assertIn('1/1',self.run_one())
        data=collection.load('宝箱巡查')
        self.assertEqual(data['opened'],[self.m.id])
        self.assertNotIn('hook_leg',data)
        self.assertEqual(data['hook_history'][0]['setup'],'123')
        self.assertGreater(data['steps'],1)
        self.assertEqual(self.keys,['F','F'])
        self.assertEqual(st.progress()[self.m.id],'已确认')

    def test_f9_while_latching_never_reissues(self):
        self.simulate()
        self.c.tap.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_one)
        self.assertEqual(collection.load('宝箱巡查')['hook_leg']['stage'],'issued')
        self.assertRaises(Stop,self.run_one)
        self.assertRaises(Stop,ch.resume_report,self.at,1,[self.m.id],'new')
        self.c.tap.assert_called_once()
        self.c.walk.assert_not_called()
        self.assertFalse(st.progress())

    def test_pause_between_steps_requires_fresh_landmarks_and_no_second_hook(self):
        self.simulate()
        walking=self.c.walk.side_effect
        self.c.walk.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_one)
        self.assertEqual(collection.load('宝箱巡查')['hook_leg']['stage'],'walk')
        self.c.walk.side_effect=walking
        self.assertIn('1/1',ch.collect(self.c,self.at,1,[self.m.id],'new',hooks=True))
        self.assertEqual(self.keys,['F','F'])
        self.assertEqual(collection.load('开箱记录')[self.m.id]['ticket'],'new')

    def test_no_prompt_does_not_jump_or_open(self):
        self.simulate()
        with patch.object(ch,'opening',return_value=False),patch.object(ch,'retry_entrance') as retry:
            self.assertRaises(Stop,self.run_one)
            retry.assert_not_called()
        self.assertEqual(self.keys,['F'])
        self.assertEqual(st.progress()[self.m.id],'到附近')
        self.assertEqual(collection.load('宝箱巡查')['hook_leg']['stage'],'near')
        self.assertFalse(collection.load('开箱记录'))

    def test_overshoot_never_enters_normal_ground_movement(self):
        self.simulate()
        def leave(*args):self.pose=replace(self.f,y=220)
        self.c.walk.side_effect=leave
        with patch.object(ch,'step_over') as jump:
            self.assertRaisesRegex(Stop,'运动与预计',self.run_one)
            jump.assert_not_called()
        self.c.walk.assert_called_once()
        self.assertEqual(self.keys,['F'])
        self.assertFalse(st.progress())

    def test_last_check_before_transfer_has_not_sent_the_key(self):
        self.simulate()
        with patch('vision.same_spot',return_value=False):
            self.assertRaisesRegex(Stop,'按键前',self.run_one)
        self.assertNotIn('hook_leg',collection.load('宝箱巡查'))
        self.assertFalse(self.keys)
        self.assertFalse(st.progress())

    def test_ambiguous_prompt_has_no_join_and_no_jump(self):
        self.simulate()
        with patch('hook_map.observe',return_value=dict(suggested_setup=None)):
            self.assertRaisesRegex(Stop,'唯一对应',self.run_one)
        self.c.walk.assert_not_called()
        self.assertFalse(self.keys)

    def test_all_mode_still_requires_an_independent_chest_receipt(self):
        self.simulate()
        with patch.object(ch,'choose_target',return_value=self.m):
            self.assertIn('1/1',collection.run(self.c,self.at,1,False,'all',hooks=True))
        data=collection.load('宝箱巡查')
        self.assertTrue(collection.verified_batch(data,1))
        self.assertEqual(self.keys,['F','F'])
        self.assertFalse(collection.snapshot(self.at)['all_marked'])
        self.assertEqual(data['receipt_tickets'],{self.m.id:'all'})

    def test_no_reward_after_hook_does_not_count_or_retrigger(self):
        self.simulate()
        with patch.object(ch,'proof',return_value={}):
            self.assertRaises(Stop,self.run_one)
        self.assertEqual(st.progress()[self.m.id],'待核验')
        self.assertFalse(collection.load('开箱记录'))
        self.assertFalse(collection.load('宝箱巡查')['opened'])
        self.assertRaises(Stop,self.run_one)
        self.assertEqual(self.keys,['F','F'])

    def test_hook_selection_not_forwarded_without_explicit_request(self):
        for task,params,expected in [('ChestRun',{},[3,[]]),('ChestRun',{'hooks':True},[3,[],False,True]),
                         ('CollectAll',{},[3,False]),('CollectAll',{'hooks':True},[3,False,True])]:
            with patch.object(api,'launch',side_effect=Stop('test only')) as launch:
                self.assertRaisesRegex(Stop,'test only',api.process,self.at,task,
                                     dict(commit=True,**params),threading.Event(),True,None)
                self.assertEqual(launch.call_args.args[-1],expected)

    def test_side_clearance_checks_an_obstacle_outside_the_center_ray(self):
        obstacle=dict(x=287.7,y=206.25,radius=.2)
        self.assertTrue(self.s.segment(self.f,289,205))
        self.assertFalse(self.s.envelope(self.f,'WD',1,0,3,[obstacle]))
        self.assertTrue(self.s.envelope(self.f,'D',1,0,3,[obstacle]))

    def test_stalled_stops(self):
        self.simulate()
        self.c.walk.side_effect=None
        self.assertRaises(Stop,self.run_one)
        self.assertLessEqual(self.c.walk.call_count,2)
        self.assertEqual(self.keys,['F'])
        self.assertFalse(st.progress())

    def setup_search(self,trigger=258):
        import hook_scout
        self.simulate()
        self.pose=replace(self.start,x=242)
        self.scout_row=dict(aim=self.leg['aim'],landing=self.leg['landing'],target=self.row['target'],
                            origin=[250.,205.],pitch=.5,npc=[],
                            cells=[[i,j,5000,int(16<=i<=30)] for i in range(-40,42) for j in range(-14,15)])
        self.data={self.m.id+'/123':self.scout_row}
        self.enterContext(patch.object(hook_scout,'table',return_value=self.data))
        self.hooks=[('123',3,tuple(self.leg['aim']),tuple(self.leg['landing']))]
        self.enterContext(patch('hook_map.index',return_value=self.hooks))
        self.enterContext(patch('prism_task.hook_at',side_effect=lambda *a,**kw:(930,151) if self.pose.x>=trigger else None))
        old=self.c.walk.side_effect
        def walk(key,seconds):
            if self.keys:return old(key,seconds)
            state=collection.load('宝箱巡查')['hook_watch']
            self.assertEqual(state['moving']['key'],key)
            r=math.radians(self.pose.angle+45*hs.KEYS.index(key))
            n=.32+15*seconds
            self.pose=replace(self.pose,x=self.pose.x+math.cos(r)*n,y=self.pose.y+math.sin(r)*n)
        self.c.walk.side_effect=walk

    def test_walks_to_view_before_transfer_and_verified_chest(self):
        self.setup_search()
        self.assertIn('1/1',self.run_one())
        report=collection.load('宝箱巡查')
        search,=report['hook_observations']
        self.assertGreater(search['steps'],1)
        self.assertGreaterEqual(search['last'][0],258)
        self.assertNotIn('hook_watch',report)
        self.assertEqual(self.keys,['F','F'])
        self.assertEqual(report['opened'],[self.m.id])

    def test_interrupted_search_uses_actual_position_without_duplicate_key(self):
        self.setup_search()
        walk=self.c.walk.side_effect
        def interrupt(*args):
            walk(*args)
            raise Stop('F9')
        self.c.walk.side_effect=interrupt
        self.assertRaisesRegex(Stop,'F9',self.run_one)
        d=collection.load('宝箱巡查')
        self.assertTrue(d['hook_watch']['moving'])
        self.assertNotIn('hook_leg',d)
        self.assertFalse(self.keys)
        self.c.walk.side_effect=walk
        self.assertRaises(Stop,ch.collect,self.c,self.at,1,[self.m.id],'wrong')
        self.assertIn('1/1',ch.collect(self.c,self.at,1,[self.m.id],'next',hooks=True))
        self.assertEqual(self.keys,['F','F'])
        report=collection.load('宝箱巡查')
        self.assertEqual(report['steps'],self.c.walk.call_count)

    def test_search_rejects_overshoot_and_no_ground_fallback(self):
        self.setup_search()
        self.c.walk.side_effect=lambda *a:setattr(self,'pose',replace(self.pose,y=214))
        with patch.object(ch,'step_over') as jump:
            self.assertRaisesRegex(Stop,'运动与预计',self.run_one)
            self.assertRaises(Stop,ch.collect,self.c,self.at,1,[self.m.id],'next',hooks=True)
            self.assertFalse(self.keys)
            self.c.walk.assert_called_once()
            jump.assert_not_called()

    def test_exhausted_search_does_not_jump_or_interact(self):
        self.setup_search(trigger=9999)
        with patch.object(ch,'step_over') as jump,patch.object(ch,'opening') as opening:
            self.assertIn('0/1',self.run_one())
            jump.assert_not_called()
            opening.assert_not_called()
        report=collection.load('宝箱巡查')
        self.assertIn(self.m.id,report['skipped'])
        item,=report['hook_observations']
        self.assertLessEqual(item['steps'],12)
        self.assertIn(len(item['missed']),[1,2,3])
        self.assertFalse(self.keys)
        self.assertFalse(collection.load('开箱记录'))

    def test_wrong_identity_stops_after_scout_before_transfer(self):
        self.setup_search()
        with patch('hook_map.observe',return_value=dict(suggested_setup='different')):
            self.assertRaisesRegex(Stop,'唯一对应',self.run_one)
        self.assertFalse(self.keys)
        self.assertIn('hook_watch',collection.load('宝箱巡查'))

    def test_preview_and_reject_second_visible_setup_or_unreachable_landing(self):
        import hook_scout as v
        self.setup_search()
        preview=bridge.preview(self.at,[self.m.id])
        self.assertFalse(preview['viewpoints'][self.m.id]['123']['verified'])
        rows=v.charts(self.m,self.surf)
        self.assertTrue(v.select(self.pose,self.m,self.surf,rows,[]))
        self.hooks.append(('124',2,(282,206,140),(285,211,100)))
        self.assertFalse(v.select(self.pose,self.m,self.surf,rows,[]))
        self.hooks.pop()
        with patch.object(bridge,'can_finish',return_value=False):
            self.assertFalse(v.select(self.pose,self.m,self.surf,rows,[]))
        self.assertFalse(v.select(self.pose,self.m,self.surf,rows,[dict(x=262,y=205,radius=11)]))
        self.assertFalse(v.select(replace(self.pose,y=188),self.m,self.surf,rows,[]))
        self.assertFalse(v.select(replace(self.pose,angle=-90),self.m,self.surf,rows,[]))
        self.assertFalse(v.select(replace(self.pose,count=5),self.m,self.surf,rows,[]))
        self.assertFalse(v.charts(replace(self.m,access='upper'),self.surf))
        self.assertFalse(v.charts(replace(self.m,unlock_marker=True),self.surf))
        self.scout_row['aim']=[888,222,300]
        self.assertFalse(v.charts(self.m,self.surf))
        self.c.walk.assert_not_called()
        self.assertFalse(self.keys)

    def test_search_table_revision_digest_and_landing_binding(self):
        from hashlib import sha256
        import hook_scout as v
        root=self.tmp
        p=root/v._FILE
        with patch.object(st,'BASE',root):
            self.assertFalse(v.table())
            doc=dict(version=1,source=hs._DIGEST,rev=st.REV,entries={'test':42})
            src=json.dumps(doc).encode()
            p.write_bytes(src)
            with patch.object(v,'_DIGEST',sha256(src).hexdigest()):
                self.assertEqual(v.table(),doc['entries'])
                with patch.object(st,'REV','other'):self.assertFalse(v.table())
                with patch.object(hs,'_DIGEST','other'):self.assertFalse(v.table())
                p.write_bytes(src+b'!')
                self.assertFalse(v.table())

    def test_normal_stride_only_shortens_for_a_supported_view(self):
        import hook_scout as v
        self.setup_search()
        self.scout_row['cells']=[[i,j,5000,int(16<=i<=20)] for i in range(13,24) for j in range(-10,11)]
        f=replace(self.start,x=252)
        self.assertEqual(f.direction(self.m),'W')
        dt=v.intercept(f,self.m,'W',1.12,[])
        self.assertGreater(dt,0)
        self.assertLess(dt,1.12)
        s=v.views(self.scout_row,'123',f.angle,[],[])
        self.assertFalse(s.safe(f.x,f.y))
        self.assertFalse(s.safe(f.x+11.8*1.12,f.y))
        self.assertEqual(s.distance(replace(f,x=f.x+11.8*dt)),0)
        self.assertEqual(v.intercept(f,self.m,'D',1.12,[]),1.12)
        self.assertEqual(v.intercept(f,self.m,'W',.26,[]),.26)
        self.assertEqual(v.intercept(f,self.m,'W',1.12,[dict(x=259,y=205,radius=5)]),1.12)
        with patch.object(bridge,'can_finish',return_value=False):
            self.assertEqual(v.intercept(f,self.m,'W',1.12,[]),1.12)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_pace_only_accepts_a_single_policy_for_all_speeds_within_budget(self):
        import hook_scout as v
        from types import SimpleNamespace
        s=SimpleNamespace()
        def trial(s,f,blocks,speed):
            if s.max_duration==.27 and speed==18:return None
            return 3 if s.max_duration>=.215 else 5
        with patch.object(v,'simulate',side_effect=trial):
            self.assertTrue(v.pace(s,self.start,[],3))
            self.assertEqual(s.max_duration,.215)
            self.assertFalse(v.pace(s,self.start,[],2))

    def test_expired_search_retires_only_unlatched_moves(self):
        self.setup_search()
        self.c.walk.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_one)
        d=collection.load('宝箱巡查')
        d['hook_watch']['at']-=500
        ch.save_report(d)
        self.assertRaisesRegex(Stop,'已过期',ch.collect,self.c,self.at,1,[self.m.id],'new',hooks=True)
        report=collection.load('宝箱巡查')
        self.assertEqual(report['phase'],'暂停')
        self.assertEqual(len(report['hook_observations']),1)
        self.assertNotIn('hook_watch',report)
        self.c.walk.assert_called_once()
        self.assertFalse(self.keys)
        self.assertFalse(st.progress())
