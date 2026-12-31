from dataclasses import replace
from unittest.mock import Mock,patch
import threading
import numpy as np
import atlas_store as st
from atlas_cv import Fix
import atlas_job
import city_entry as ce
import grid_hook as gh
import grid_scout as gs
import grid_vantage as gv
import silver_api as api
from client import Stop
from test_map_fixture import MapCase


class GridHookTest(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gh.TARGET,floor='surface')
        self.at.db[self.m.id]=self.m
        self.box=self.at.db['BX0104']
        self.start=Fix(*ce.GATES[gh.GATE][-1],-136.,1.37,23,.2)
        self.leg=dict(setup=gh.KEY,aim=[2412.91,2339.25,34201.7],landing=[2416.54,2342.88,34098.7])
        self.land=replace(self.start,x=self.leg['landing'][0],y=self.leg['landing'][1])
        self.c=Mock()
        self.c.cancel=threading.Event()
        self.d=dict(phase='入口',grid=self.m.id,source='job',ticket='job',marker='mock',setup=gh.KEY)
        self.data=dict(id=gh.TARGET)
        def mock(key,**kw):return self.enterContext(patch(key,**kw))
        self.patch=mock
        mock('grid_hook.bind',return_value=(self.data,self.leg,None,'mock'))
        mock('grid_scout.layout',return_value=self.data)
        mock('prism_task.profile',return_value={})
        mock('prism_task.with_key',return_value={})
        mock('prism_task.visible',return_value=False)
        mock('field_runner.ready',return_value=False)
        mock('grid_vantage.area',return_value=Mock())
        mock('chest_routes.failed',return_value=[])
        mock('hook_map.index',return_value=[(gh.KEY,2,self.leg['aim'],self.leg['landing'])])
        self.tokens=(np.full((80,2),22,np.float32),np.zeros((80,32),np.uint8))

    def issue_setup(self):
        a=np.zeros((48,48,3),np.uint8)
        self.patch('chest_hook.pair',side_effect=[(a,a+1,self.start,self.start),(a+2,a+3,self.start,self.start)])
        self.match=self.patch('chest_hook.match',return_value=(960,210))
        self.patch('grid_hook.Pad',return_value=Mock(safe=lambda x,y:True))
        self.patch('grid_hook.simulate')
        self.patch('grid_hook.same_view',return_value=True)
        self.patch('grid_hook.describe',return_value=self.tokens)
        self.patch('vision.same_spot',return_value=True)
        self.patch('chest_hook.locator',return_value=Mock(fix=lambda im:self.start))
        self.patch('chest_hook.unopposed',return_value=True)
        self.last=self.patch('prism_task.hook_at',return_value=(929,141))
        self.c.grab.return_value=a+4
        gh.write(self.d)

    def pending(self):
        with patch('grid_hook.describe',return_value=self.tokens):
            features=gh.encode(None)
        self.d.update(phase=gh.ISSUED,before=[self.start.x,self.start.y,self.start.angle],
                      features=features,issued='job')
        gh.write(self.d)

    def test_interrupted_key_is_verification_only(self):
        self.issue_setup()
        def cut(*args):
            self.assertEqual(gh.saved()['phase'],gh.ISSUED)
            raise Stop('F9')
        self.c.tap.side_effect=cut
        with self.assertRaisesRegex(Stop,'F9'):gh.run(self.c,self.at,self.m,'one')
        self.assertEqual(atlas_job.outcome('gridscout',self.m.id,'one',Stop('F9')),'待核验')
        with patch('grid_hook.verify',side_effect=Stop('复核')):
            with self.assertRaisesRegex(Stop,'复核'):gh.run(self.c,self.at,self.m,'two')
        self.assertEqual(gh.saved()['issued'],'one')
        self.c.tap.assert_called_once_with('F',.135)
        self.c.walk.assert_not_called()

    def test_no_prompt(self):
        self.issue_setup()
        self.match.return_value=None
        with self.assertRaises(Stop):gh.run(self.c,self.at,self.m,'one')
        self.assertEqual(gh.saved()['phase'],'入口')
        self.c.tap.assert_not_called()

    def test_fresh_prompt_missing(self):
        self.issue_setup()
        self.last.return_value=None
        with self.assertRaises(Stop):gh.run(self.c,self.at,self.m,'one')
        self.c.tap.assert_not_called()

    def test_other_angle(self):
        with self.assertRaises(Stop):gh.approach(replace(self.start,angle=-95.6),self.leg)
        with self.assertRaises(Stop):gh.approach(replace(self.start,x=self.start.x+3),self.leg)

    def test_wrong_landing(self):
        self.pending()
        self.patch('grid_hook.Pad',return_value=Mock(safe=lambda x,y:True))
        self.patch('chest_hook.pair',return_value=(None,None,self.start,self.start))
        with self.assertRaisesRegex(Stop,'落在预期'):gh.run(self.c,self.at,self.m,'two')
        self.assertEqual(gh.saved()['phase'],gh.ISSUED)
        self.c.tap.assert_not_called()
        self.c.walk.assert_not_called()

    def test_landing_needs_hud(self):
        self.pending()
        self.patch('chest_hook.pair',return_value=(None,None,self.land,self.land))
        self.patch('grid_hook.Pad')
        self.patch('chest_hook.confirm_landing')
        self.patch('grid_vantage.observe',side_effect=Stop('任务不符'))
        with self.assertRaisesRegex(Stop,'任务不符'):gh.run(self.c,self.at,self.m,'two')
        self.assertEqual(gh.saved()['phase'],gh.ISSUED)
        self.c.tap.assert_not_called()

    def test_corrupt_ledger(self):
        self.pending()
        st.write_json(self.world/(gh.NAME+'.json'),dict(self.d,phase='入口'))
        with self.assertRaises(Stop):gh.run(self.c,self.at,self.m,'one')
        self.c.begin.assert_not_called()

    def test_landmark_decode(self):
        self.pending()
        one,two=gh.decode(self.d['features'])
        self.assertTrue(np.array_equal(one,self.tokens[0]) and np.array_equal(two,self.tokens[1]))
        for raw in ['','???','BA==',None]:
            with self.assertRaises(Stop):gh.decode(raw)

    def test_cross_job_binding(self):
        self.pending()
        gh.write(dict(self.d,marker='different'))
        with self.assertRaises(Stop):gh.run(self.c,self.at,self.m,'one')
        self.c.begin.assert_not_called()

    def test_local_step_conflict(self):
        st.write_json(self.world/'观察核心-SP2306.json',dict(phase='短步前',hook_source='other'))
        with self.assertRaises(Stop):gh.prepare(self.at,self.m)

    def test_preview_and_invalid_flags(self):
        self.pending()
        pre=api.process(self.at,'GridScout',dict(gh.FLAGS,id=gh.TARGET),threading.Event(),False,None)
        self.assertFalse(pre['hook']['reissue'])
        self.assertEqual(pre['hook']['inputs'],0)
        self.assertNotIn('features',pre['hook']['checkpoint'])
        for opts in [dict(hooks=True),dict(travel=True),dict(hooks=1,travel=True),
                     dict(gh.FLAGS,grip=True),dict(gh.FLAGS,carry=True)]:
            with self.assertRaises(ValueError):api.prepare(self.at,'GridScout',dict(opts,id=gh.TARGET))

    def test_active_transfer(self):
        with patch('collection.load',side_effect=lambda k:{'hook_leg':{'stage':'issued'}} if k=='宝箱巡查' else {}):
            with self.assertRaises(Stop):gh.scope(self.at,self.m,self.box)

    def test_mixed_stationary_receipt(self):
        d=dict(id=self.m.id,index=gs._INDEX,ticket='one',phase='已看到核心',confirmed_frames=2,
               hook_source='job',solved=False,collected=False,detected=True,revision=st.REV,vantage=gv.DIGEST)
        d['checksum']=gh.ct.digest(d)
        self.assertTrue(gv.complete(d))
        self.assertFalse(gs.complete(d,self.m.id,'one'))
        gh.write(dict(self.d,ticket='one',phase='已看到核心',issued='job',landing=self.leg['landing'][:2],
                      observer=d['checksum']))
        self.assertTrue(gs.complete(d,self.m.id,'one'))
        self.assertFalse(gs.complete(d,self.m.id,'two'))
