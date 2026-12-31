"""Synthetic chest street access, route selection, interruption and one-shot receipts."""
import threading
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np

import atlas_store as st
import chest_run as ch
import collection as co
import city_chest as cc
import city_routes as city
import grid_lane as lane
import silver_api as api
from atlas_cv import Fix
from client import Stop
from test_map_fixture import MapCase


class TestCityChest(MapCase):
    def setUp(self):
        super().setUp()
        template=self.tmp/'synthetic'
        template.mkdir()
        np.savez(template/'chest_key.npz',key=np.arange(300,dtype=np.uint8).reshape(10,10,3))
        self.enterContext(patch('city_view.ROOT',template))
        m=self.m=replace(self.at.db['BX0101'],x=1200.,y=205.,unlock_marker=False)
        self.at.db={m.id:m}
        h=np.zeros((337,337),np.int16)
        goal=np.zeros_like(h,bool)
        goal[162,168]=True
        # Only the centre row leads to the viewpoint.
        cost=np.full_like(h,np.inf,dtype=float)
        cost[:163,168]=np.arange(162,-1,-1)
        parent=np.zeros_like(h,np.int32)
        parent[:162,168]=np.arange(1,163)*337+168
        self.chart=cc.Approach(m.id,[m.x,m.y,100],h,goal,cost,parent)
        self.enterContext(patch.object(cc,'bank',return_value={m.id:self.chart}))
        vertices=np.array([[m.x-i*.512,m.y,m.z] for i in range(1650,30,-10)])
        links=np.array([[i,i+1,0]for i in range(len(vertices)-1)])
        self.graph=city.Streets(vertices,links,np.arange(len(vertices)))
        for k,v in [('city_routes.network',self.graph),('city_routes.panels',[]),('prism_task.profile',{}),
                    ('prism_task.visible',False),('field_runner.ready',False),('chest_run.exploring',True),
                    ('field_runner.profile',self.tmp/'runner'),('chest_run.icon_rows',{}),('chest_run.words',[]),
                    ('chest_run.same_spot',True),('chest_run.read_prompt',None),('chest_run.toast',dict(晶体=5,盎司=100)),('oksp_receipt.cross_check',dict(conflict=False)),
                    ('chest_run.capture_receipt',[np.full((1080,1920,3),n,np.uint8) for n in range(2)]),
                    ('gate_route.near_panel',False)]:
            self.enterContext(patch(k,return_value=v))
        (self.tmp/'runner').touch()
        self.prompt=self.enterContext(patch('chest_run.prompt',return_value=('基础宝箱',(1020,540))))
        self.f=Fix(*vertices[0,:2],90.,1.36,22,.23)
        self.f=replace(self.f,x=float(self.f.x),y=float(self.f.y))
        st.write_json(self.world/'上次定位.json',dict(x=self.f.x,y=self.f.y))
        self.fix=self.enterContext(patch('chest_run.position',side_effect=lambda *a,**k:self.f))
        self.c=Mock(cancel=threading.Event())
        self.c.grab.return_value=np.zeros((1080,1920,3),np.uint8)
        self.pause=-1
        def walk(key,sec):
            x,y=lane.direction(self.f.angle+45*cc_travel.scout.KEYS.index(key))
            self.f=replace(self.f,x=self.f.x+16*x*sec,y=self.f.y+16*y*sec)
            if self.c.walk.call_count==self.pause:raise Stop('F9')
        import city_travel as cc_travel
        self.c.walk.side_effect=walk

    def run_box(self,ticket='first-run'):
        co.run(self.c,self.at,1,False,ticket,streets=True)

    def test_readonly_preview_and_boolean_opt_in(self):
        with patch('silver_api.launch',side_effect=AssertionError):
            def request(**k):return api.process(self.at,'CollectAll',dict(count=1,**k),threading.Event(),False,None)
            self.assertNotIn('street_candidates',request())
            preview=request(travel=True)['street_candidates']
            self.assertEqual(preview['inputs'],0)
            self.assertFalse(preview['verified'])
            self.assertGreater(preview['routes'][0]['distance'],720)
            for bad in [1,'true',None]:self.assertRaises(ValueError,request,travel=bad)
            self.assertRaises(ValueError,request,travel=True,safes=True)
            self.assertRaises(PermissionError,request,travel=True,commit=True)
        self.assertFalse(ch.STATE.exists())

    def test_recover_far_target_from_before_720_range(self):
        self.pause=3
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.assertGreater(self.f.distance(self.m),720)
        self.assertFalse(co.snapshot(self.at,count=1)['can_start'])
        self.assertRaises(Stop,ch.collect,self.c,self.at,1,[],'other-run')
        self.assertRaises(Stop,co.run,self.c,self.at,1,False,'other-run')
        self.run_box('next-run')
        self.c.tap.assert_called_once_with('F')
        report=co.load('宝箱巡查')
        self.assertNotIn('street_leg',report)
        self.assertTrue(co.verified_batch(report,1))

    def test_no_prompt_waits_no_second_walk(self):
        self.prompt.return_value=None
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box)
        moves=self.c.walk.call_count
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box,'again-run')
        self.assertEqual(self.c.walk.call_count,moves)
        self.c.tap.assert_not_called()

    def test_edited_terrain_or_missing_marker(self):
        for diff in [dict(uncertain=True),dict(z=101),dict(unlock_marker=None),
                     dict(unlock_marker=True),dict(item='chest_gold'),dict(access='steps')]:
            self.assertFalse(self.chart.matches(replace(self.m,**diff)))
        self.at.db['BX0700']=replace(self.m,id='BX0700',x=1203.)
        self.assertFalse(cc.allowed(self.at,self.m,None,{},{}))

    def test_late_first_step_replans_only_after_stable_fixes(self):
        import city_travel as travel
        walk=self.c.walk.side_effect
        self.c.walk.side_effect=lambda *_:None
        with patch('city_traffic.sample',side_effect=Stop('F9')):
            with self.assertRaisesRegex(Stop,'F9'):self.run_box()
        info=cc.context(self.m.id)
        d=travel.read(self.m,info)
        self.assertEqual((d['steps'],d['traffic_wait']['rounds']),(1,0))
        here=replace(self.f,x=self.f.x+4.6)
        self.assertTrue(travel.first_settle(d,info,here))
        self.assertFalse(travel.first_settle(d,dict(info,source='BX0202'),here))
        for row in (dict(d,steps=2),dict(d,traffic_wait=dict(d['traffic_wait'],seen=True))):
            self.assertFalse(travel.first_settle(row,info,here))
        for bad in (replace(here,angle=here.angle+6),replace(here,x=self.f.x+8)):
            self.assertFalse(travel.first_settle(d,info,bad))
        with patch.object(travel,'fix',return_value=replace(here,y=here.y+1)):
            with self.assertRaisesRegex(Stop,'站稳'):travel.verify_settle(self.c,here,d,lambda:None)
        self.assertEqual(self.c.walk.call_count,1)
        self.f=here
        self.c.walk.side_effect=walk
        self.pause=2
        with self.assertRaisesRegex(Stop,'F9'):self.run_box('again')
        row=travel.read(self.m,info)
        self.assertEqual((row['steps'],row['origin']),(2,[here.x,here.y]))
        self.assertNotIn('traffic_wait',row)
        self.c.tap.assert_not_called()

    def test_rewind_only_for_recent_flat_street(self):
        import city_travel as ct
        t=ct.pilot.Track([[100.,100.,20.,0],[150.,100.,20.,0]])
        t.cursor=float(t.arc[32])
        d=dict(seconds=.18,cursor=t.cursor,last=list(t.p[32,:2]),stalls=0,
               recent=list(t.arc[12:33:2]),phase='walk')
        f=replace(self.f,x=t.p[18,0],y=101.)
        self.assertTrue(ct.possible_push(d,dict(street_box='BX0101'),f))
        self.assertFalse(ct.possible_push(d,{},f))
        self.assertRaises(Stop,ct.rewind,t,d,replace(f,y=104.))
        self.assertRaises(Stop,ct.rewind,t,d,replace(f,x=t.p[37,0]))
        t.p[20,3]=7
        self.assertRaises(Stop,ct.rewind,t,d,f)
        t.p[20,3]=0
        new=ct.rewind(t,d,f)
        self.assertEqual(new['cursor'],t.arc[18])
        self.assertEqual((new['recent'],new['seconds'],d['seconds']),([],0.,.18))

    def test_lateral_return_requires_flat_recent_clear_strip(self):
        import city_travel as ct
        t=ct.pilot.Track([[100.,100.,200.,3],[100.,130.,200.,3]])
        t.fixtures=[]
        t.clearance=Mock()
        t.clearance.near.return_value=[]
        t.cursor=float(t.arc[12])
        y=float(t.p[12,1])
        d=dict(seconds=.18,cursor=t.cursor,last=[104.4,y],stalls=0)
        f=replace(self.f,x=111.6,y=y,angle=118.)
        self.assertEqual(ct.return_key(t,d,f,[]),'SD')
        self.assertIsNone(ct.return_key(t,d,replace(f,x=105.),[]))
        self.assertRaises(Stop,ct.return_key,t,d,f,[dict(x=108.,y=y,radius=2.)])
        self.assertRaises(Stop,ct.return_key,t,dict(d,strip_return=2),f,[])
        self.assertRaises(Stop,ct.return_key,t,d,replace(f,x=113.),[])
        t.p[13,3]=7
        self.assertRaises(Stop,ct.return_key,t,d,f,[])
        self.assertEqual(t.cursor,t.arc[12])

    def test_open_road_checks_entire_short_stride_against_walls(self):
        import city_pilot as cp
        from unittest.mock import Mock
        f=replace(self.f,x=100.,y=100.,angle=90.)
        t=cp.Track([[100.,100.,500.,0],[130.,100.,500.,0]])
        t.fixtures=[]
        t.max_pulse=.18
        t.clearance=Mock()
        t.clearance.near.return_value=[1]
        t.clearance.allows.return_value=True
        t.street_stride=True
        key,sec,*_=t.step(f,[],None,13.)
        self.assertEqual((key,sec),('W',.18))
        args=t.clearance.allows.call_args.args
        self.assertAlmostEqual(np.linalg.norm(args[2]-args[1]),6.5)
        t.clearance.allows.return_value=False
        self.assertRaises(cp.NoStride,t.step,f,[],None,13.)
        self.c.walk.assert_not_called()

    def test_coast_requires_flat_clear_ground_and_stable_fixes(self):
        import city_travel as ct
        from unittest.mock import Mock
        f=self.f
        d=dict(last=[f.x-5,f.y],seconds=.06,phase='walk',walls=[])
        data=dict(street_box='BX0202')
        self.assertTrue(ct.short_coast(d,data,f))
        self.assertFalse(ct.short_coast(d,{},f))
        self.assertFalse(ct.short_coast(d,data,replace(f,x=f.x+1.5)))
        t=ct.pilot.Track([[f.x-5,f.y,200.,0],[f.x+5,f.y,200.,0]])
        t.fixtures=[]
        t.clearance=Mock()
        t.clearance.near.return_value=[]
        with patch('city_routes.panels',return_value=[]),patch.object(ct,'fix',return_value=f):
            ct.confirm_coast(self.c,t,d,f,lambda:None,None)
            self.assertEqual((t.cursor,d['brake_steps']),(0.,3))
            t.clearance.near.return_value=[0]
            t.clearance.allows.return_value=False
            self.assertRaisesRegex(Stop,'受阻',ct.check_coast,t,d,f)
            t.p[2,3]=4
            self.assertRaisesRegex(Stop,'换层',ct.check_coast,t,d,f)
        with patch.object(ct,'fix',return_value=replace(f,x=f.x+.7)):
            self.assertRaisesRegex(Stop,'站稳',ct.confirm_coast,self.c,t,d,f,lambda:None,None)
        self.c.walk.assert_not_called()

    def test_teleport_after_pause(self):
        self.pause=4
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.f=replace(self.f,y=self.f.y+75)
        self.assertRaisesRegex(Stop,'位置异常',self.run_box,'second-run')
        self.assertEqual(self.c.walk.call_count,4)
        self.c.tap.assert_not_called()

    def test_no_repeated_f_after_interruption(self):
        self.c.tap.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.assertRaises(Stop,self.run_box,'again-run')
        self.assertEqual(self.c.tap.call_count,1)
        self.assertEqual(st.progress()[self.m.id],'操作待定')
        self.assertFalse(co.load('开箱记录'))

    def test_stale_frames_do_not_count_twice(self):
        frame=self.c.grab()
        with patch('chest_run.capture_receipt',return_value=[frame,frame.copy()]):
            self.assertRaisesRegex(Stop,'奖励证据',self.run_box)
        self.assertEqual(st.progress()[self.m.id],'待核验')
        self.assertRaises(Stop,self.run_box,'again-run')
        self.c.tap.assert_called_once_with('F')

    def test_only_one_amount_fails(self):
        with patch('chest_run.toast',return_value={'晶体':5}):
            self.assertRaisesRegex(Stop,'奖励证据',self.run_box)
        self.assertFalse(co.load('开箱记录'))
        self.c.tap.assert_called_once_with('F')

    def test_last_position_guard(self):
        pos=replace(self.f,x=self.m.x-3.)
        self.fix.side_effect=None
        self.fix.return_value=replace(pos,x=pos.x+2)
        with self.assertRaisesRegex(Stop,'位置变化'):
            ch.opening(self.c,self.m,pos,detect=self.prompt,street=self.chart)

    def test_changed_hold_or_marker_during_walk(self):
        def change(*a):
            st.mark(self.m.id,'待核验')
        self.c.walk.side_effect=change
        self.assertRaisesRegex(Stop,'街道任务',self.run_box)
        self.c.walk.assert_called_once()
        self.c.tap.assert_not_called()
