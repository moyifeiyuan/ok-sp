"""Local synthetic odometry and capture ownership checks."""
import unittest
import threading
import numpy as np
import cv2
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock,patch
from atlas_cv import Fix
from client import Stop
from bg_capture import WindowFrames
import atlas_motion as motion
import silver_api as api


class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(124)
        a=rng.integers(0,256,size=(185,185,3),dtype=np.uint8)
        cls.img=cv2.GaussianBlur(a,(5,5),1.)
        cls.f=Fix(711.,508.,0.,1.37,26,.21)

    def move(self,x=0.,y=0.,angle=0):
        m=cv2.getRotationMatrix2D(tuple(motion.CENTER),angle,1.)
        m[:,2]+=[x,y]
        return cv2.warpAffine(self.img,m,(185,185))

    def test_axes_and_rotation(self):
        ref=motion.Anchor(self.img,self.f)
        for x,y,theta in ((0,3,0),(-4,0,0),(1,2,2),(-2,1,-2)):
            f=ref.locate(self.move(x,y,theta))
            self.assertAlmostEqual(f.angle,theta,delta=.15)
            self.assertAlmostEqual(f.x,self.f.x-1.37*x,delta=.15)
            self.assertAlmostEqual(f.y,self.f.y-1.37*y,delta=.15)
        ref=motion.Anchor(self.img,replace(self.f,angle=90.))
        self.assertAlmostEqual(ref.locate(self.move(y=3)).x,self.f.x+4.11,delta=.1)

    def test_reverse(self):
        values=[0,0,1,2,3,4,5,5,5,4,3,2,2,2,2]
        frames=[self.move(y=i) for i in values]
        ts=np.arange(len(frames))*.055
        g=replace(self.f,y=self.f.y-2.74)
        report,_=motion.analyse(frames,ts,self.f,g)
        self.assertTrue(report['reversal'])
        self.assertGreater(report['return_cm'],145)
        self.assertFalse(motion.analyse(frames,ts,self.f,g,heading=90)[0]['reversal'])
        with self.assertRaises(Stop):motion.analyse(frames,ts,self.f,self.f)

    def test_no_false_reverse(self):
        values=[0,0,1,1,1,2,2,3,3,3,3,3]
        frames=[self.move(y=i) for i in values]
        d,_=motion.analyse(frames,np.arange(len(values))*.06,self.f,replace(self.f,y=self.f.y-4.11))
        self.assertFalse(d['reversal'])

    def test_rejected(self):
        for f in (replace(self.f,count=7),replace(self.f,error=1.),replace(self.f,scale=1.5)):
            with self.assertRaises(Stop):motion.Anchor(self.img,f)
        with self.assertRaises(Stop):motion.Anchor(self.img[:100],self.f)
        ref=motion.Anchor(self.img,self.f)
        with self.assertRaises(Stop):ref.locate(np.zeros_like(self.img))
        for times in ([0]*6,np.arange(6)*.3,[0,.04,.08,.12,.13,float('nan')]):
            with self.assertRaises(Stop):motion.analyse([self.img]*6,times,self.f,self.f)

    def test_interrupted(self):
        check=Mock(side_effect=Stop('F9'))
        with self.assertRaisesRegex(Stop,'F9'):
            motion.analyse([self.img]*6,np.arange(6)*.03,self.f,self.f,check=check)

    def test_wgc_crops(self):
        for size in ((1920,1080),(1600,900)):
            sample=motion.Burst(size)
            a=np.zeros((1080,1920,4),np.uint8)
            a[50:235,98:283,:3]=self.img
            b=cv2.resize(a,size)
            for i in range(6):sample(b,.05*i)
            crop=sample.crops()[0]
            expected=cv2.resize(b,(1920,1080))[50:235,98:283,:3]
            self.assertLess(np.abs(crop.astype(float)-expected).mean(),1)
            sample(b,.25)
            self.assertIsNone(motion.feedback(sample,self.f,self.f,'W'))

    def test_sampling_never_repeats_action(self):
        source=object.__new__(WindowFrames)
        source.lock=threading.Lock()
        source.size=1920,1080
        c=SimpleNamespace(frames=source)
        action=Mock(side_effect=Stop('F9'))
        with self.assertRaisesRegex(Stop,'F9'):motion.record(c,action)
        action.assert_called_once_with()
        self.assertIsNone(source._sampler)
        other=Mock()
        source.subscribe(other)
        action=Mock()
        self.assertIsNone(motion.record(c,action))
        action.assert_called_once_with()
        self.assertIs(source._sampler,other)
        source.unsubscribe(other)

    def test_read_only(self):
        with patch('atlas_motion.probe',return_value={'inputs':0}) as p:
            self.assertEqual(api.process(None,'MotionProbe',{},threading.Event(),False,None),{'inputs':0})
            for args in ({'commit':True},{'seconds':2},{'id':'SP2306'}):
                with self.assertRaises(ValueError):api.process(None,'MotionProbe',args,threading.Event(),True,None)
            self.assertEqual(p.call_count,1)
