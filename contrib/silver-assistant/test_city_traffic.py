"""Deterministic street video fixtures. No game or progress data."""
from unittest import TestCase
from unittest.mock import patch,Mock
import threading
import silver_api as api
from client import Stop
import numpy as np,cv2,city_traffic as t
def scene(x,y,d,seed=81):
 rng=np.random.default_rng(seed)
 a=rng.integers(0,255,(270,480),np.uint8)
 a=cv2.GaussianBlur(a,(5,5),1)
 b=a.copy()
 tile=rng.integers(0,255,(58,44),np.uint8)
 tile=cv2.GaussianBlur(tile,(3,3),.6)
 a[y:y+58,x:x+44]=tile
 b[y:y+58,x+d:x+44+d]=tile
 b[1,1]^=1
 return a,b


def crossing(x,y,d):
    return [scene(x,y,dx)[1] for dx in (0,round(d/2),d)]


class Traffic(TestCase):
    def test_slow_and_fast_crossings(self):
        for d in (4,-5,18,-16):
            self.assertEqual(t.burst(crossing(286,133,d))['state'],'moving')

    def test_ignore_shoulder_and_treetops(self):
        for x,y in ((150,120),(290,50)):
            self.assertEqual(t.burst(crossing(x,y,12))['state'],'quiet')

    def test_ambiguous_and_camera_motion(self):
        a,b=scene(286,133,0)
        self.assertEqual(t.motion(a,b)['state'],'quiet')
        self.assertEqual(t.motion(a,a)['state'],'frozen')
        self.assertEqual(t.motion(a*0,b*0+1)['state'],'uncertain')
        self.assertEqual(t.motion(a,np.roll(a,5,axis=1))['state'],'camera')

    def test_sample_at_screen_resolution(self):
        c=Mock()
        c.grab.side_effect=[cv2.cvtColor(cv2.resize(a,(1920,1080),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
                            for a in crossing(229,120,18)]
        with patch.object(t,'exploring',return_value=True):
            self.assertEqual(t.sample(c)['state'],'moving')
        self.assertEqual(c.sleep.call_count,2)
        c.grab.side_effect=[np.zeros((30,30,3),np.uint8)]
        with patch.object(t,'exploring',return_value=True),self.assertRaises(Stop):t.sample(c)
        c.walk.assert_not_called()

    def test_readonly(self):
        event=threading.Event()
        with patch.object(t,'probe',return_value={'inputs':0}) as probe:
            self.assertEqual(api.process(None,'StreetProbe',{},event,False,None),{'inputs':0})
            for params in ({'commit':True},{'x':1}):
                with self.assertRaises(ValueError):api.process(None,'StreetProbe',params,event,True,None)
            probe.assert_called_once_with(event)
