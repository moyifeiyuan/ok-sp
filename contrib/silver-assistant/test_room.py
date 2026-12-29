"""Warehouse navigation and receipts with synthetic observations only."""
import time
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np

from test_map_fixture import MapCase
import atlas_store as store
import safe_task as safe
import indoor_lock as loc
from client import Stop
from vision import Word

class Room(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id='SP3556',x=2308.7,y=580.5)
        self.nav=dict(mode='puzzle',target='SP3556',phase='寻路',last=[2256,597],leg=[2276,588])
        self.fix=dict(x=2256,y=597,error=.5,count=19,at=time.time())
        store.write_json(self.world/'机关寻路.json',self.nav)
        store.write_json(self.world/'上次定位.json',self.fix)
        self.c=Mock()
        self.a=np.zeros((1080,1920,3),np.uint8)
        self.c.grab.return_value=self.a
        self.enterContext(patch('indoor_lock.exploring',return_value=True))
        self.enterContext(patch('field_runner.ready',return_value=False))
    def test_entry(self):
        self.assertTrue(loc.entry(self.m))
        self.assertFalse(loc.entry(replace(self.m,id='SP3558')))
        for fields in (dict(count=5),dict(x=2266),dict(at=time.time()-611),dict(at=time.time()+66)):
            store.write_json(self.world/'上次定位.json',dict(self.fix,**fields))
            self.assertFalse(loc.entry(self.m))
        store.write_json(self.world/'上次定位.json',self.fix)
        for fields in (dict(leg=[2211,590]),dict(phase='到附近'),dict(target='SP3558')):
            store.write_json(self.world/'机关寻路.json',dict(self.nav,**fields))
            self.assertFalse(loc.entry(self.m))
    def test_unique_marker(self):
        y,x=np.mgrid[-15:16,-15:16]
        d=np.abs(y)+np.abs(x)
        icon=(d<=6)|((12<=d)&(d<=14))
        self.a[565:596,268:299][icon]=(232,220,255)
        self.assertEqual(loc.marker(self.a),(283,580))
        self.a[465:496,368:399][icon]=(255,254,210)
        self.assertEqual(loc.marker(self.a),(283,580))
        self.a[465:496,368:399][icon]=(232,220,255)
        self.assertIsNone(loc.marker(self.a))
    def test_read(self):
        text=[Word('觅闻锁箱',145,423),Word('收集周围的线索，解开保险箱的密码',272,464)]
        for extra,want in [(['16m'],16),(['2m','5m'],None),(['92m'],None),([],None)]:
            with patch('indoor_lock.words',return_value=text+[Word(s,114,492) for s in extra]):
                self.assertEqual(loc.range_of(self.a),want)
        with patch('indoor_lock.marker',return_value=(292,594)),patch('indoor_lock.range_of',side_effect=[9,8,9,8,9]):
            with self.assertRaises(Stop):loc.observe(self.c)
    def test_room_walk(self):
        observations=[(17,(283,580)),(13,(294,597)),(9,(319,628)),(6,(399,691)),(3,(744,805)),(2,(974,821))]
        with patch('safe_task.prompt',return_value=True),patch('indoor_lock.observe',side_effect=observations),patch('indoor_lock.marker',side_effect=[p for n,p in observations]):
            loc.approach(self.c,self.m,Mock())
        self.assertEqual([c.args[0] for c in self.c.walk.call_args_list],['A']*4+['SA'])
        self.c.tap.assert_not_called()
    def test_stall_or_marker_move(self):
        with patch('indoor_lock.observe',return_value=(9,(320,628))),patch('indoor_lock.marker',return_value=(320,629)):
            with self.assertRaises(Stop):loc.approach(self.c,self.m,Mock())
        self.c.walk.assert_called_once()
        with patch('indoor_lock.observe',return_value=(7,(320,628))),patch('indoor_lock.marker',return_value=(530,628)):
            with self.assertRaises(Stop):loc.approach(self.c,self.m,Mock())
        self.c.walk.assert_called_once()
    def test_only_receipts_from_one_burst(self):
        evidence=dict(晶体=20,盎司=4000,声望=40)
        for frames,expected in [([None,{},evidence,evidence,{}],evidence),([None,evidence],None),
              ([evidence,{},evidence,evidence],None),([evidence,evidence,dict(晶体=5)],None),
              ([dict(声望=30),dict(声望=30)],None)]:
            with patch.object(safe,'exploring',side_effect=lambda f:f is not None),patch('chest_run.toast',side_effect=lambda a:a):
                self.assertEqual(safe.sidebar(frames),expected)

    def test_animation_before_first_key(self):
        state=safe.Reels('0000',0)
        with patch('safe_task.read',side_effect=[None,None,state,state,state,state,None,None]),patch('safe_task.verify',return_value={'晶体':20,'盎司':4000}):
            self.assertTrue(safe.turn(self.c,'1000',Mock(),settle=True))
        self.c.tap.assert_called_once_with('W',.08)

    def test_exit_rechecks_profile_and_landmarks(self):
        from chest_run import point
        import numpy as np
        ticket='same-task'
        store.mark(self.m.id,'已确认')
        store.write_json(self.world/'开箱记录.json',{self.m.id:dict(ticket=ticket,at=time.time())})
        pat=np.arange(867,dtype=np.uint8).reshape(17,17,3)
        np.savez(self.world/'仓库出口.npz',n=pat,w=pat)
        self.a[113:130,103:120]=pat
        self.a[211:228,160:177]=pat
        self.assertTrue(loc.facing_exit(self.a,pat,pat))
        with self.assertRaises(Stop):loc.leave(self.c,self.m,'other-task')
        self.c.walk.assert_not_called()
        road=point(2256,597)
        local=Mock()
        local.fix.side_effect=[Stop(),Stop(),Stop(),road]
        local.stable.return_value=road
        with patch('ash_flow.near_map',return_value=local),patch('safe_task.tracked',return_value=False),patch('indoor_lock.waypoint',side_effect=[('landmark',685),('landmark',689),('landmark',693)]):
            self.assertIs(loc.leave(self.c,self.m,ticket),road)
            self.assertEqual(self.c.walk.call_count,3)
            with self.assertRaises(Stop):loc.leave(self.c,self.m,ticket)
    def test_return_to_street_or_stop(self):
        import chest_run
        from chest_run import point
        d=dict(safes=True,opened=['SP3556'],return_room=['SP3556','task1'])
        self.at.db['SP3556']=self.m
        with patch('indoor_lock.leave',side_effect=[Stop(),point(2256,597)]) as leave:
            with self.assertRaises(Stop):chest_run.resume_position(self.c,self.at,d)
            self.assertIn('return_room',d)
            chest_run.resume_position(self.c,self.at,d)
            self.assertNotIn('return_room',d)
            self.assertEqual(leave.call_args.args[-1],'task1')
