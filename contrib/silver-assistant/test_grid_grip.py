"""Offline GridGrip tests. No capture, user progress or real keyboard input."""
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock,patch
import numpy as np
import atlas_job
import grid_grip as gg
import silver_api as api
from client import Stop
from test_map_fixture import MapCase
from vision import Word


class GripTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gg.TARGET,floor='surface',x=4968,y=612.8)
        self.at.db[gg.TARGET]=self.m
        self.nodes=[gg.ch.Fix(x,y,yaw,1.37,23,.3) for x,y,yaw,_,_ in gg.STOPS]
        self.a=np.zeros((1080,1920,3),np.uint8)
        self.b=self.a.copy()
        self.b[320,640]=255
        self.c=MagicMock()
        self.ticket='b'*32

    def test_validation_and_preview(self):
        with patch.object(api,'launch') as launch:
            def call(**p):return api.process(self.at,'GridGrip',p,Event(),False,None)
            out=call(id=gg.TARGET)
            self.assertFalse(out['flight_configured'] or out['solved'] or out['collected'])
            for p in [{},{'id':'GT0002'},{'id':gg.TARGET,'throw':True}]:
                with self.assertRaises(ValueError):call(**p)
            with self.assertRaises(PermissionError):call(id=gg.TARGET,commit=True)
            launch.assert_not_called()
        with self.assertRaises(Stop):gg.references()

    def test_no_replay_after_uncertain_action(self):
        for phase,following in zip(gg.PENDING,[(1,2),(2,),(4,),(6,7),()]):
            for i in range(-1,8):
                if i in following:gg.resume({'phase':phase},i)
                else:
                    with self.assertRaises(Stop):gg.resume({'phase':phase},i)
        with self.assertRaises(Stop):gg.resume({'phase':'核心握持已核实'},7)

    def test_different_floors_and_unstable_frames(self):
        f=self.nodes[1]
        self.assertTrue(gg.near(f,1))
        for g in (replace(f,y=646),replace(f,angle=130),replace(f,count=12)):
            self.assertFalse(gg.near(g,1))
        self.assertTrue(gg.stable(self.a,self.b,f,f))
        self.assertFalse(gg.stable(self.a,self.a,f,f))
        self.assertFalse(gg.stable(self.a,self.b,f,replace(f,x=f.x+2)))

    def test_dismount_icon_can_overlap_flight_controls(self):
        t=np.random.default_rng(31).integers(0,256,(27,71,3),dtype=np.uint8)
        self.a[854:881,1800:1871]=t
        with patch.object(gg,'exploring',return_value=False),patch.object(gg,'flying',return_value=True) as flying:
            self.assertFalse(gg.ride(self.a,{'ride':t}))
            flying.return_value=False
            self.assertTrue(gg.ride(self.a,{'ride':t}))

    def test_no_v_when_wrong_landing(self):
        self.c.grab.return_value=self.a
        with patch.object(gg,'fix',return_value=self.nodes[1]),patch.object(gg,'ride',return_value=True), \
                patch.object(gg,'deck',return_value=False):
            with self.assertRaises(Stop):gg.dismount(self.c,{},MagicMock())
        self.c.tap.assert_not_called()

    def test_too_late_for_flight(self):
        with patch.object(gg,'held_keys') as keys,patch.object(gg.time,'monotonic',side_effect=[0,1.15]):
            with self.assertRaises(Stop):gg.glide(self.c,{})
            self.assertEqual([call.args[1] for call in keys.call_args_list],['W','D',' '])

    def test_flight_needs_two_distinct_hints(self):
        for valid in [False,True]:
            self.c.grab.side_effect=[self.a,self.b if valid else self.a,self.b]
            with patch.object(gg,'held_keys') as keys,patch.object(gg,'hint',return_value=True), \
                    patch.object(gg,'flying',return_value=True), \
                    patch.object(gg.time,'monotonic',side_effect=[0,.4,.5,.55 if valid else 1.1]):
                if valid:gg.glide(self.c,{})
                else:
                    with self.assertRaises(Stop):gg.glide(self.c,{})
                self.assertEqual([call.args[1] for call in keys.call_args_list],
                                 ['W','D',' ',' ','WA'] if valid else ['W','D',' '])

    def test_only_an_aligned_single_candidate(self):
        t=np.random.default_rng(2).integers(0,256,(194,188,3),dtype=np.uint8)
        t[65:109,54:110]=(46,208,245)
        ref={'box':t}
        self.a[557:751,865:1053]=t
        self.assertEqual(gg.candidate(self.a,ref),(959,654))
        self.a[557:751,400:588]=t
        self.assertIsNone(gg.candidate(self.a,ref))
        self.a[557:751,865:1053]=0
        self.assertIsNone(gg.candidate(self.a,ref))

    def test_carry_needs_four_corners_and_gold(self):
        a=self.a
        a[438:650,858:1063]=(218,198,170)
        self.assertFalse(gg.carried(a))
        a[510:565,913:996]=(45,200,250)
        self.assertTrue(gg.carried(a))
        a[410:530,835:960]=0
        self.assertFalse(gg.carried(a))

    def test_meter_ambiguity_and_disagreement(self):
        base=[Word('关闭故障电网',168,420,.86),Word('使用液银操控，将电激核心搬运到指',250,464,.91),
              Word('P按下重置',159,552,.8)]
        for full,tight,expected in [('11m','12m',None),('1lm','11m',11),('1lm','1lm',None),('11m*','11m',11)]:
            with patch.object(gg,'words',side_effect=[base+[Word(full,110,522,.8)],[Word(tight,110,522,.8)]]*3):
                self.assertEqual(gg.meters(self.a),expected)

    def test_parasol_to_grip_dispatch(self):
        events=[]
        self.c.grab.return_value=self.a
        def land(c,ref,save):
            events.append('land')
            save('下马待核验',self.nodes[1])
            return self.nodes[2]
        def line_up(c,f,ref,i,save):
            self.assertEqual((f,i),(self.nodes[2],2))
            events.append('line_up')
        def take(c,ref,profile,save):
            events.append('grip')
            save('抓取待核验',self.nodes[7])
        with patch.object(gg.prism,'profile',return_value={}),patch.object(gg.prism,'visible',return_value=False), \
                patch.object(gg,'references'),patch.object(gg,'fix',return_value=self.nodes[0]), \
                patch.object(gg.cam,'observer'),patch.object(gg.field_runner,'profile'), \
                patch.object(gg.field_runner,'ready',return_value=False),patch.object(gg,'ride',return_value=False), \
                patch.object(gg,'exploring',return_value=True),patch.object(gg,'deck',return_value=False), \
                patch.object(gg.canopy,'near',return_value=True),patch.object(gg,'prepare',return_value=self.nodes[0]), \
                patch.object(gg,'glide',side_effect=lambda *a:events.append('fly')), \
                patch.object(gg,'dismount',side_effect=land),patch.object(gg,'approach',side_effect=line_up), \
                patch.object(gg,'grab',side_effect=take),patch.object(gg,'holding',side_effect=[Stop('F9'),(self.nodes[7],12)]):
            with self.assertRaises(Stop):gg.run(self.c,self.at,self.ticket)
            self.assertEqual(gg.record()['phase'],'抓取待核验')
            self.assertFalse(gg.complete(gg.record(),self.ticket))
            with self.assertRaises(Stop):gg.run(self.c,self.at,'c'*32)
            gg.prism.visible.return_value=True
            gg.run(self.c,self.at,'d'*32)
            self.assertTrue(gg.complete(gg.record(),'d'*32))
            self.assertEqual(events,['fly','land','line_up','grip'])
            self.assertFalse(gg.st.progress())

    def test_recheck_only_when_held(self):
        self.c.grab.return_value=self.a
        with patch.object(gg.prism,'profile',return_value={}),patch.object(gg.prism,'visible',return_value=True), \
                patch.object(gg,'holding',return_value=(self.nodes[7],12)),patch.object(gg,'held_keys') as keys:
            gg.run(self.c,self.at,self.ticket)
            self.assertTrue(gg.record()['already_held'])
            self.assertEqual(atlas_job.outcome('gridgrip',gg.TARGET,self.ticket),'结束')
            self.assertEqual(atlas_job.outcome('gridgrip',gg.TARGET,'old'),'目标未达')
            self.assertFalse(gg.record()['solved'] or gg.record()['collected'] or gg.st.progress())
            self.c.tap.assert_not_called()
            self.c.button.assert_not_called()
            keys.assert_not_called()

    def test_grip_input_releases_even_on_interrupt(self):
        self.c.grab.return_value=self.a
        self.c.button.side_effect=[Stop('F9'),None]
        save=MagicMock()
        with patch.object(gg,'pair',side_effect=lambda c,t:self._simulate_pair(t)), \
                patch.object(gg,'words',return_value=[Word('抓取',1820,785,.9),Word('观察',1820,825,.9)]), \
                patch.object(gg.lift,'objective',return_value=12),patch.object(gg.ch,'grid_departure',return_value=False), \
                patch.object(gg,'aligned',return_value=(960,650)),patch.object(gg.cam,'match',return_value=.99), \
                patch.object(gg,'same_spot',return_value=True),patch.object(gg,'fix',return_value=self.nodes[7]):
            with self.assertRaises(Stop):gg.grab(self.c,{'walk':self.a},{},save)
        self.assertEqual([k.args for k in self.c.button.call_args_list],[('L',True),('L',False)])
        save.assert_called_once_with('抓取待核验',self.nodes[7])

    def _simulate_pair(self,test):
        for a in (self.a,self.b):test(a,self.nodes[7])
        return self.b,self.nodes[7]
