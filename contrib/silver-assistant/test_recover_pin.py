"""Local fixtures only, no player images or live input."""
from dataclasses import replace
import json, threading
from unittest.mock import patch,MagicMock
import numpy as np
from client import Stop
from test_map_fixture import MapCase
from silver_api import prepare,process
import recover_pin as rp
from atlas_cv import Fix

def fix(x,y=454):
    return Fix(x,y,-90.,1.37,28,.28)

class PinTests(MapCase):
    def setUp(self):
        super().setUp()
        self.c=MagicMock()
        self.pin=replace(self.at.db['GT0001'],id=rp.ID,item='explore_pin',x=3850.1,y=452.5,uncertain=True)
        self.at.db[rp.ID]=self.pin

    def test_api_preview_and_commit(self):
        def run(**kw):return process(self.at,'Recover',kw,threading.Event(),False,None)
        with patch('silver_api.launch') as start:
            self.assertTrue(run()['map_match'])
            with self.assertRaises(PermissionError):run(commit=True)
            with self.assertRaises(ValueError):prepare(self.at,'Recover',{'id':'GT0001'})
            with self.assertRaises(ValueError):prepare(self.at,'Recover',{'commit':1})
            self.at.db.pop(rp.ID)
            self.assertFalse(run()['map_match'])
            with self.assertRaises(ValueError):run(commit=True)
            start.assert_not_called()
    def test_wrong_map(self):
        for changed in [dict(item='explore_grid'),dict(x=3857),dict(floor='indoor')]:
            self.at.db[rp.ID]=replace(self.pin,**changed)
            with self.assertRaises(Stop):rp.validate(self.at)
    def test_walk_guard(self):
        for p in (fix(3950,470),fix(3980),fix(3845),replace(fix(3900),count=15),replace(fix(3900),error=1)):
            with self.assertRaises(Stop):rp.walk(self.c,p,MagicMock())
        self.c.walk.assert_not_called()
    def test_stuck(self):
        p=fix(3910)
        with patch.object(rp.runner,'ready',return_value=False),patch.object(rp.ch,'position',return_value=p):
            with self.assertRaisesRegex(Stop,'直街受阻'):rp.walk(self.c,p,MagicMock())
        self.assertEqual(self.c.walk.call_count,2)
        self.c.tap.assert_not_called()
    def test_invalid_move(self):
        with patch.object(rp.runner,'ready',return_value=False),patch.object(rp.ch,'position',return_value=fix(3851)):
            with self.assertRaisesRegex(Stop,'跳变'):rp.walk(self.c,fix(3910),MagicMock())
        self.c.tap.assert_not_called()
    def test_reached_already_ready(self):
        np.savez(rp.runner.profile(),**{k:np.zeros(1) for k in ('active','standby','digit','active2','standby2','digit2')})
        with patch.object(rp.ch,'position',return_value=fix(3851)),patch.object(rp,'stable',return_value=['在场','可切换']):
            rp.run(self.c,self.at,'ticket')
        data=json.loads((self.world/'图钉恢复.json').read_text('utf8'))
        self.assertEqual(data['stage'],'可用')
        self.assertEqual(data['recovered'],[])
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()
    def test_no_recovery_from_location(self):
        with patch.object(rp,'exploring',return_value=True),patch.object(rp,'read_slots',return_value=['力竭','可切换']):
            with self.assertRaises(Stop):rp.stable(self.c,{},finish=True)
        with patch.object(rp,'exploring',return_value=False):
            with self.assertRaises(Stop):rp.stable(self.c,{})
        self.c.tap.assert_not_called()
    def test_two_matching_frames(self):
        a,b=['力竭','力竭'],['在场','可切换']
        with patch.object(rp,'exploring',return_value=True),patch.object(rp,'read_slots',side_effect=[a,a,b,None,b,b]):
            self.assertEqual(rp.stable(self.c,{},finish=True),b)
        self.assertEqual(self.c.grab.call_count,6)
        self.assertEqual(rp.summary(a,b),[1,2])
        self.assertEqual(rp.summary(['在场','力竭'],b),[2])
    @patch('recover_pin.exploring',return_value=True)
    def test_read_slots(self,scene):
        rng=np.random.default_rng(42)
        a=np.zeros((1080,1920,3),np.uint8)
        refs={}
        for x,y,u,v,k in [(181,790,176,820,''),(102,894,99,927,'2')]:
            refs['digit'+k]=rng.integers(0,255,(15,15,3),np.uint8)
            refs['active'+k]=rng.integers(0,255,(24,25,3),np.uint8)
            gray=rng.integers(0,120,(24,25,1),np.uint8)
            refs['standby'+k]=gray+rng.integers(0,56,(24,25,3),np.uint8)
            a[y:y+24,x:x+25]=gray
        self.assertEqual(rp.read_slots(a,refs),['力竭','力竭'])
        a[790:814,181:206]=refs['active']
        a[894:918,102:127]=refs['standby2']
        self.assertIsNone(rp.read_slots(a,refs))
        a[927:942,99:114]=refs['digit2']
        self.assertEqual(rp.read_slots(a,refs),['在场','可切换'])
        a[894:918,102:127]=refs['active2']
        self.assertIsNone(rp.read_slots(a,refs))
    def test_no_partial_fallback(self):
        np.savez(rp.runner.profile(),**{k:np.zeros(1) for k in ('active','standby','digit','active2','standby2','digit2')})
        with patch.object(rp.runner,'state',side_effect=['','active4','active4']):
            self.assertFalse(rp.runner.ready(self.c))
        with patch.object(rp.runner,'state',side_effect=['','active4','']):
            with self.assertRaises(Stop):rp.runner.ready(self.c)
        self.c.tap.assert_not_called()
