"""Synthetic images, simulated camera and permission checks. Does not send input."""
import threading
from dataclasses import replace
from unittest.mock import patch,MagicMock
from test_map_fixture import MapCase
from silver_api import prepare,process
from client import Stop,cv2,np
from vision import Word
import gate_view as gv
from chest_run import point

class GateTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0001'],id=gv.GATE)
        self.at.db[gv.GATE]=self.m
    def test_permissions(self):
        with patch('silver_api.launch') as launch:
            res=process(self.at,'GateAim',{'id':gv.GATE},threading.Event(),False,None)
            self.assertTrue(res['preview'])
            with self.assertRaises(PermissionError):
                process(self.at,'GateAim',{'id':gv.GATE,'commit':True},threading.Event(),False,None)
            for name,p in [('GateView',{'id':gv.GATE,'commit':True}),('GateAim',{'id':'GT0002'}),
                           ('GateAim',{'id':gv.GATE,'dx':44}),('GateView',{'id':'BX0104'})]:
                self.assertRaises(ValueError,prepare,self.at,name,p)
            launch.assert_not_called()
    def test_pair(self):
        q={'lamp':gv.Hit((957,542),15,.89),'pad':gv.Hit((641,223),13,.77)}
        self.assertTrue(gv.pair(q,q)['aligned'])
        for x in ({},dict(lamp=q['lamp']),dict(q,lamp=gv.Hit((970,542),15,.91))):
            self.assertRaises(Stop,gv.pair,q,x)
        swapped=dict(q,lamp=q['pad'],pad=q['lamp'])
        self.assertRaises(Stop,gv.pair,swapped,swapped)
    def test_dialog_blocks(self):
        with patch.object(gv,'exploring',return_value=True),patch.object(gv,'words',return_value=[Word('交谈',900,532)]):
            self.assertRaises(Stop,gv.inspect_frame,None)
    def test_far_away(self):
        c=MagicMock()
        with patch('ash_flow.reliable',return_value=point(3287,615)):
            self.assertRaisesRegex(Stop,'过远',gv.observe,c,self.m,None)
        c.grab.assert_not_called()
        c.swivel.assert_not_called()
    def test_no_change_before_input(self):
        c=MagicMock()
        with patch.object(gv,'exploring',return_value=True),patch.object(gv,'same_spot',return_value=False):
            self.assertRaises(Stop,gv.check_fresh,c,None,{'lamp':[920,525],'pad':[550,245]})
        c.swivel.assert_not_called()
    def scenario(self,offsets,control=True,failed=False):
        c=MagicMock()
        views=[(dict(offset=[x,y],aligned=abs(x)<=32 and abs(y)<=55),None) for x,y in offsets]
        with patch.object(gv,'local_image'),patch.object(gv,'Detector'),patch.object(gv,'progress',return_value={}),patch.object(gv,'check_fresh'),patch.object(gv,'observe',side_effect=views):
            if failed:
                with self.assertRaises(Stop):gv.run(c,self.m,control)
            else:
                result=gv.run(c,self.m,control)
                self.assertFalse(result['solved'])
                self.assertEqual(result['moves'],c.swivel.call_count)
        c.button.assert_not_called()
        c.tap.assert_not_called()
        c.walk.assert_not_called()
        return [v.args[0] for v in c.swivel.call_args_list]
    def test_feedback(self):
        for sign in (1,-1):
            steps=self.scenario([(365*sign,7),(102*sign,3),(13*sign,6)])
            self.assertEqual(steps,[76*sign,22*sign])
    def test_no_response_overshoot_and_limits(self):
        self.assertEqual(self.scenario([(137,1)],False),[])
        self.assertEqual(self.scenario([(137,144)],failed=True),[])
        self.assertEqual(self.scenario([(480,20)],failed=True),[])
        self.assertEqual(self.scenario([(151,0),(151,0)],failed=True),[33])
        self.assertEqual(self.scenario([(151,0),(-62,0)],failed=True),[33])
        self.assertEqual(len(self.scenario([(332,0),(300,0),(195,0),(98,0)],failed=True)),3)
    def test_does_not_touch_pending(self):
        c=MagicMock()
        with patch.object(gv,'progress',return_value={gv.GATE:'待核验'}),patch.object(gv,'local_image') as ref:
            self.assertRaises(Stop,gv.run,c,self.m,True)
            ref.assert_not_called()
        with patch.object(gv,'local_image',side_effect=Stop('缺少标定图')):
            self.assertRaisesRegex(Stop,'标定',gv.run,c,self.m,True)
        c.swivel.assert_not_called()
        c.button.assert_not_called()
    @staticmethod
    def synthetic_reference(seed):
        rng=np.random.default_rng(seed)
        ref=np.zeros((720,1280,3),np.uint8)
        for (x,y,r,b),_,_ in gv.OBJECTS.values():
            texture=rng.integers(0,256,((b-y)//2,(r-x)//2),np.uint8)
            ref[y:b,x:r]=cv2.cvtColor(cv2.resize(texture,(r-x,b-y)),cv2.COLOR_GRAY2BGR)
        return ref
    def test_synthetic_lamp_and_pad(self):
        ref=self.synthetic_reference(12)
        detector=gv.Detector(ref)
        hits=detector.scan(ref)
        self.assertEqual(set(hits),{'lamp','pad'})
        shifted=cv2.warpAffine(ref,np.float32([[1,0,-185],[0,1,-190]]),(1280,720))
        fresh=detector.scan(cv2.resize(shifted,(1920,1080)))
        self.assertTrue(gv.pair(fresh,detector.scan(shifted))['aligned'])
        for name,((x,y,r,b),_,_) in gv.OBJECTS.items():
            missing=ref.copy()
            missing[y:b,x:r]=0
            self.assertNotIn(name,detector.scan(missing))
        self.assertFalse(detector.scan(np.zeros_like(ref)))
    def test_other_synthetic_scenes(self):
        detector=gv.Detector(self.synthetic_reference(12))
        for seed in range(4):
            self.assertFalse(detector.scan(self.synthetic_reference(seed)))
