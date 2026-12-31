"""No game, inputs or local map. Exercise the actual scout loop on an invented path."""
from dataclasses import replace
import hashlib
import threading
from unittest.mock import MagicMock,patch
import numpy as np

import grid_scout as gs
import atlas_store as st
from client import Stop
from atlas_cv import Fix
from atlas_job import outcome
from silver_api import prepare,process
from test_map_fixture import MapCase


class ScoutFixture(MapCase):
    def setUp(self):
        super().setUp()
        self.m=m=replace(self.at.db['GT0002'],floor='surface',x=120,y=112)
        self.at.db[m.id]=m
        self.line=[[120,100-i*.5,50] for i in range(29)]
        self.info=dict(id=m.id,at=[120,112],instance=7,scout=self.line,core_views=2,base_views=3,
                       points={'core':[120,78,95],'pedestal':[120,100,50],'chest_frame':[120,112,50]})
        self.path=self.world/'电网空间.json'
        st.write_json(self.path,dict(schema=1,revision=st.REV,grids={m.id:self.info}))
        self.enterContext(patch.object(gs,'_INDEX',hashlib.sha256(self.path.read_bytes()).hexdigest()))
        self.f=Fix(120,100,0,1.36,21,.29)
        self.c=MagicMock()
        self.i=0
        def frame():
            self.i+=1
            return np.full((20,20,3),self.i%255,np.uint8)
        self.c.grab.side_effect=frame
        def walk(key,seconds):
            self.assertEqual(key,'W')
            self.f=replace(self.f,y=self.f.y-seconds*16)
        self.c.walk.side_effect=walk
        self.enterContext(patch('chest_run.position',side_effect=lambda *a,**k:self.f))
        self.meters=self.enterContext(patch('grid_core.meters',return_value=8))
        self.seen=self.enterContext(patch('grid_core.detect',return_value=(962,514)))
        self.enterContext(patch('field_runner.ready',return_value=False))
        self.enterContext(patch('field_runner.profile',return_value=self.path))
        self.enterContext(patch('chest_routes.failed',return_value=[]))


class ScoutTests(ScoutFixture):
    def test_preview_does_not_launch(self):
        with patch('silver_api.launch',side_effect=AssertionError):
            result=process(self.at,'GridScout',{'id':self.m.id},threading.Event(),False,None)
            self.assertEqual(result['route'],self.line)
            self.assertFalse(result['solved'])
            with self.assertRaises(PermissionError):
                process(self.at,'GridScout',{'id':self.m.id,'commit':True},threading.Event(),False,None)
            with self.assertRaises(ValueError):
                prepare(self.at,'GridScout',{'id':self.m.id,'via':[]})

    def test_wrong_map_or_changed_index_never_walks(self):
        self.assertIsNone(gs.layout(replace(self.m,x=121)))
        with patch.object(st,'REV','updated'):
            self.assertIsNone(gs.layout(self.m))
        self.path.write_text('{}',encoding='utf8')
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'new')
        self.c.begin.assert_not_called()

    def test_rerun_uses_live_fix_no_old_action(self):
        self.c.walk.side_effect=Stop('F9')
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'old')
        self.assertEqual(gs.record()['phase'],'短步前')
        self.f=replace(self.f,y=86)
        gs.run(self.c,self.at,self.m,'new')
        self.assertEqual(self.c.walk.call_count,1)
        self.assertEqual(outcome('gridscout',self.m.id,'old'),'目标未达')
        self.assertEqual(outcome('gridscout',self.m.id,'new'),'结束')

    def test_only_confirms_observation(self):
        gs.run(self.c,self.at,self.m,'new')
        self.assertGreater(self.c.walk.call_count,3)
        self.assertTrue(gs.complete(gs.record(),self.m.id,'new'))
        self.assertEqual(st.progress(),{})
        self.c.button.assert_not_called()
        self.c.click.assert_not_called()
        self.c.tap.assert_not_called()

    def test_no_detection_no_success(self):
        self.seen.side_effect=[(964,515),None]
        gs.run(self.c,self.at,self.m,'test')
        self.assertEqual(outcome('gridscout',self.m.id,'test'),'目标未达')
        self.assertFalse(gs.record()['solved'])

    def test_mismatch_no_movement(self):
        self.meters.side_effect=[6,8]
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'test')
        self.c.walk.assert_not_called()

    def test_stale_frame_no_movement(self):
        self.c.grab.side_effect=None
        self.c.grab.return_value=np.zeros((60,60,3),np.uint8)
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'test')
        self.c.walk.assert_not_called()

    def test_off_route_no_movement(self):
        self.f=replace(self.f,x=124)
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'test')
        self.c.walk.assert_not_called()

    def test_stuck_is_bounded(self):
        self.c.walk.side_effect=None
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'test')
        self.assertEqual(self.c.walk.call_count,2)
        self.assertEqual(gs.record()['phase'],'位移异常')

    def test_pending_result_no_movement(self):
        with patch.object(st,'progress',return_value={self.m.id:'待核验'}):
            with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'test')
        self.c.begin.assert_not_called()
