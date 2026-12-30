from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock,patch,call
import numpy as np
import prism_task as p
import silver_api as api
import atlas_job as job
from client import Stop
from vision import Page,Word

class Prism(TestCase):
    def setUp(self):
        path=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(p.st,'WORLD',path))
        self.enterContext(patch.object(p.st,'progress',return_value={}))
        self.enterContext(patch.object(api,'WORLD',path))
        self.enterContext(patch.object(api,'progress',return_value={}))
        (path/'跑图角色.npz').touch()
        self.path=path/'光釜进度.json'
        self.m=NS(id=p.POINT,item='explore_calibrate',x=3446,y=627,walkable=True)
        self.at=NS(db={p.POINT:self.m})
        self.c=Mock()
        self.ref={'orb':object()}
        self.fix=p.ch.point(3457,616)
    def test_preview(self):
        with patch.object(api,'launch') as start:
            d=api.process(self.at,'Prism',{'id':p.POINT},Event(),False,print)
            self.assertTrue(d['preview'])
            self.assertFalse(d['solved'])
            with self.assertRaises(PermissionError):
                api.process(self.at,'Prism',{'id':p.POINT,'commit':True},Event(),False,print)
            for bad in ({'id':'SP3555'},{'id':p.POINT,'via':[]},{'id':p.POINT,'commit':1}):
                with self.assertRaises(ValueError):api.prepare(self.at,'Prism',bad)
            start.assert_not_called()

    def test_second_keycap(self):
        original={'hook':'same'}
        self.assertIs(p.with_key(original),original)
        file=p.st.WORLD/'走廊钩索.npz'
        for wrong in [np.zeros((19,15,3),np.uint8),np.ones((20,15,3),np.uint8),
                      np.ones((19,15,3),np.float32)]:
            np.savez(file,key=wrong)
            with self.assertRaises(Stop):p.with_key(original)
        key=np.random.default_rng(112).integers(256,size=(19,15,3),dtype=np.uint8)
        np.savez(file,key=key)
        new=p.with_key(original)
        self.assertTrue(np.array_equal(new['additional_key'],key))
        self.assertEqual(new['hook'],'same')
        self.assertNotIn('additional_key',original)

    def test_mapping(self):
        for k,v in [('item','chest'),('walkable',False),('x',3456)]:
            with patch.object(self.m,k,v),self.assertRaises(Stop):p.validate(self.m)
    def test_limit(self):
        self.assertFalse(p.near(p.ch.point(3470,578)))
        self.assertTrue(p.near(p.ch.point(3473,630)))
    def test_camera_wrap(self):
        self.assertEqual(p.cam.error(-179,178),3)
        self.assertEqual(p.cam.error(179,-179),-2)
    def test_lost_observer(self):
        with patch.object(p.cam,'observer',return_value=lambda _:False),self.assertRaises(Stop):
            p.cam.drift(self.c,self.fix,p.ch.point(3456,627),lambda _:True)
        self.c.button.assert_has_calls([call('R',True),call('R',False)])
        self.c._move.assert_not_called()
    def test_grab_failure_releases(self):
        for name,value in [('state','串联中'),('same_spot',True),('find_orb',(940,548)),
                           ('exploring',True),('words',[Word('抓取',1800,787)])]:
            self.enterContext(patch.object(p,name,return_value=value))
        self.enterContext(patch.object(p.ch,'position',return_value=self.fix))
        self.enterContext(patch.object(p,'visible',side_effect=Stop('取消')))
        with self.assertRaises(Stop):p.grab(self.c,self.ref,p.record)
        self.c.button.assert_has_calls([call('L',True),call('L',False)])
        self.assertEqual(job.outcome('prism',p.POINT,'abc',Stop()),'待核验')
    def test_pending_is_not_repeated(self):
        self.enterContext(patch.object(p,'profile',return_value=self.ref))
        self.enterContext(patch.object(p.cam,'observer'))
        for stage in ('握持已核实','放置待核验','抓取待核验','搬运中'):
            p.record(stage)
            with self.assertRaises(Stop):p.run(self.c,self.at,'task')
        self.c.button.assert_not_called()
        self.c.tap.assert_not_called()
    def test_ambiguous_landing(self):
        p.record('登台待核验',ticket='t')
        self.enterContext(patch.object(p,'profile',return_value=self.ref))
        self.enterContext(patch.object(p.cam,'observer'))
        self.enterContext(patch.object(p.ch,'position',return_value=NS(angle=-23,distance=lambda _:0)))
        self.enterContext(patch.object(p,'state',return_value='串联中'))
        self.enterContext(patch.object(p,'exploring',return_value=True))
        with self.assertRaises(Stop):p.run(self.c,self.at,'t')
        self.assertEqual(p.outcome('t'),'待核验')
        self.c.tap.assert_not_called()
    def test_ticket_and_malformed(self):
        self.path.write_text('[]')
        self.assertEqual(p.outcome('t'),'待核验')
        p.record('到达阳台',ticket='old')
        self.assertEqual(p.outcome('t'),'目标未达')
        self.assertEqual(p.outcome('old'),'结束')
        self.assertEqual(p.outcome('old',Stop()),'停止')
    def test_prompt(self):
        self.assertFalse(p.hook_at(np.zeros((1080,1920,3),np.uint8),
                                   {'hook':np.zeros((29,69,3),np.uint8)}))
        labels=[Word(a,1800,b) for a,b in [('拉近/推远',953),('投掷',996),('放下',1037)]]
        self.assertFalse(p.controls(Page(labels[:2])))
        self.assertTrue(p.controls(Page(labels)))

    def test_hook_must_match_in_both_views(self):
        a=np.zeros((1080,1920,3),np.uint8)
        def response(t):return [[None,t,.96]],None
        for first,second in [('钓索','钩索'),('钩索','钓索'),('钩索','钩索')]:
            with patch('vision.engine',side_effect=[response(first),response(second)]):
                self.assertEqual(p.hook_text(a,1234,155),first==second)
    def test_detectless_ocr_variants(self):
        a=np.zeros((1080,1920,3),np.uint8)
        for row,ok in [(['钩索',.88],True),([None,'钩索',.91],True),
                       (['钩索'],False),(['钩索',None],False),(['钩索',False],False),
                       (['钩索',float('nan')],False),(['钩索',.54],False),(['钓索',1],False)]:
            with patch('vision.engine',return_value=([row],None)):
                self.assertIs(p.hook_text(a,1234,155),ok)
    def test_ball_and_placement_are_distinct(self):
        for stage in ('调查待核验','放置待核验','握持已核实'):
            p.record(stage,ticket='t')
            self.assertEqual(p.outcome('t'),'待核验')
        p.record('已放下，未核实光路',ticket='t')
        self.assertEqual(p.outcome('t'),'目标未达')

    def test_upper_link_needs_glass_and_ray(self):
        a=np.zeros((480,1920,3),np.uint8)
        spot=(1202,150)
        self.assertIs(p.upper_profile(self.ref),self.ref)
        file=p.st.WORLD/'光釜上层.npz'
        np.savez(file,glass=np.zeros((41,41,3),np.uint8))
        with self.assertRaises(Stop):p.upper_profile(self.ref)
        t=np.random.default_rng(23).integers(256,size=(41,41,3),dtype=np.uint8)
        np.savez(file,glass=t)
        ref=p.upper_profile(self.ref)
        a[95:136,1268:1309]=t
        self.assertIsNone(p.upper_ray(a,ref,spot))
        p.cv2.line(a,(1260,126),(884,277),(255,255,255),4)
        self.assertEqual(p.upper_ray(a,ref,spot),(1288,115))
        p.cv2.line(a,(1260,126),(884,277),(215,215,215),4)
        self.assertEqual(p.upper_ray(a,ref,spot),(1288,115))
        self.assertIsNone(p.upper_ray(a,ref,None))
        self.assertIsNone(p.upper_ray(a,self.ref,spot))
        self.assertIsNone(p.upper_ray(a,ref,(1202,61)))
        a[95:136,1320:1361]=t
        self.assertIsNone(p.upper_ray(a,ref,spot))
        a[95:136,1320:1361]=0
        a[:,:1248]=255
        self.assertIsNone(p.upper_ray(a,ref,spot))

    def test_reset_on_landing_never_moves(self):
        self.enterContext(patch.object(p,'profile',return_value=self.ref))
        self.enterContext(patch.object(p.cam,'observer'))
        self.enterContext(patch.object(p,'exploring',return_value=True))
        self.enterContext(patch.object(p,'state',return_value='调查前'))
        approach=self.enterContext(patch.object(p.ch,'approach_puzzle'))
        drift=self.enterContext(patch.object(p.cam,'drift'))
        ready=self.enterContext(patch.object(p.cam,'ready'))
        p.record('到达阳台',ticket='previous')
        for f in (p.ch.point(3482,605),p.ch.point(3495,583),p.ch.point(3501,629)):
            with patch.object(p.ch,'position',return_value=f):
                self.assertIn('重置',p.run(self.c,self.at,'new'))
            self.assertEqual(p.outcome('new'),'目标未达')
            self.assertEqual(p.history()['stage'],'挑战已重置')
            self.assertFalse(p.history()['solved'])
        for fn in [self.c.tap,self.c.walk,self.c.button,drift,approach,ready]:fn.assert_not_called()

    def test_unknown_or_active_upstairs_stops(self):
        for scene in ('','串联中'):
            with self.assertRaises(Stop):p.check_return(self.c,p.ch.point(3478,598),'到达阳台',scene,p.record)
        self.assertFalse(p.check_return(self.c,self.fix,'挑战已重置','调查前',p.record))
        self.assertFalse(self.path.exists())

    def test_changed_reset_evidence(self):
        f=p.ch.point(3482,605)
        with patch.object(p,'active') as active,patch.object(p.ch,'position',return_value=self.fix),self.assertRaises(Stop):
            p.check_return(self.c,f,'到达阳台','调查前',p.record)
        active.assert_called_once_with(self.c,'调查前')
        self.assertFalse(self.path.exists())

    def approach(self):
        f=NS(x=3475.17,y=630.57,angle=-26.0)
        f.distance=lambda q: p.math.hypot(f.x-q.x,f.y-q.y)
        g=NS(x=3481.73,y=606.68,angle=-26.0)
        g.distance=lambda q: p.math.hypot(g.x-q.x,g.y-q.y)
        self.enterContext(patch.object(p,'profile',return_value=dict(glass=1)))
        self.enterContext(patch.object(p.cam,'observer'))
        self.enterContext(patch.object(p,'exploring',return_value=True))
        self.enterContext(patch.object(p,'state',return_value='串联中'))
        self.enterContext(patch.object(p,'hook_at',return_value=(1202,150)))
        self.enterContext(patch.object(p,'hook_text',return_value=True))
        self.enterContext(patch.object(p,'words',return_value=[]))
        self.enterContext(patch.object(p,'same_spot',return_value=True))
        self.enterContext(patch('field_runner.ready',return_value=False))
        self.enterContext(patch.object(p.ch,'position',side_effect=[f,f,g,g]))
        p.record('转向',ticket='old')
        return self.enterContext(patch.object(p.cam,'turn'))

    def test_resume_without_another_turn(self):
        turn=self.approach()
        with patch.object(p,'upper_ray',return_value=(1288,115)) as ray:
            p.run(self.c,self.at,'new')
        self.assertEqual(ray.call_count,4)
        turn.assert_not_called()
        self.c.tap.assert_called_once_with('F',.135)
        self.assertEqual(p.history()['orb'],[1288,115])
        self.assertTrue(p.history()['incoming'])
        self.assertFalse(p.history()['solved'])
        self.assertEqual(p.outcome('new'),'结束')

    def test_missing_final_ray_stops_before_input(self):
        self.approach()
        with patch.object(p,'upper_ray',side_effect=[(1288,115),(1288,115),None]),self.assertRaises(Stop):
            p.run(self.c,self.at,'new')
        self.c.tap.assert_not_called()
        self.assertEqual(p.history()['stage'],'转向')

    def test_after_recording_do_not_press_if_beam_vanishes(self):
        self.approach()
        with patch.object(p,'upper_ray',side_effect=[(1288,115)]*3+[None]),self.assertRaises(Stop):
            p.run(self.c,self.at,'new')
        self.c.tap.assert_not_called()
        self.assertEqual(p.outcome('new'),'待核验')
