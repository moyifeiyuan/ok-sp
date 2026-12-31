"""No external game or map. Exercise the real checkpoint, F reservation and reward journal."""
from dataclasses import replace
import threading
from unittest.mock import MagicMock,patch
import numpy as np
import atlas_job
from atlas_cv import Fix
import atlas_store as st
import chest_run as ch
import collection
import grid_carry as carry
import grid_platform as platform
import grid_prize as prize
import grid_scout as scout
import silver_api as api
from client import Stop
from test_map_fixture import MapCase


class TestPrize(MapCase):
    def setUp(self):
        super().setUp()
        self.m=m=replace(self.at.db['GT0002'],x=200,y=200,floor='surface')
        self.b=b=replace(self.at.db['BX0104'],x=200,y=200,z=32318,uncertain=True,unlock_marker=True)
        self.at.db.update({m.id:m,b.id:b})
        data=dict(instance=41,id=m.id,at=[200,200],scout=[[220,152,32280]],points=dict(
            core=[212,152,32350],pedestal=[191,193,32280],seated=[191,193,32350],
            chest_frame=[200,200,32277],light=[190,193,32300]))
        free=np.ones((90,90),bool)
        heights=np.full_like(free,2142,dtype=np.int16)
        heights[36:54,36:54]=5766
        self.area=carry.Chart(heights,free,free,~free,[200,200],45,41,.512)
        def stub(k,v):return self.enterContext(patch(k,return_value=v))
        stub('grid_chain.table',{m.id:[41,501,b.id,b.x,b.y,b.z]})
        stub('grid_scout.layout',data)
        stub('grid_platform.chart',self.area)
        stub('grid_platform.preview',dict(inputs=0))
        stub('chest_routes.failed',[])
        stub('grid_catch.saved',dict(source='original',delivery=dict(delivered=True,chart=carry.DIGEST,steps=3)))
        self.f=Fix(200,203.6,0,1.36,25,.12)
        self.c=MagicMock()
        self.n=0
        self.sent=False
        def grab():
            self.n+=1
            a=np.zeros((1080,1920,3),np.uint8)
            a[400,1612]=self.n%251
            return a
        self.c.grab.side_effect=grab
        def press(key):
            self.assertEqual(key,'F')
            self.assertEqual(prize.read(m.id)['phase'],'pending')
            self.assertEqual(st.progress()[b.id],'操作待定')
            self.sent=True
        self.c.tap.side_effect=press
        self.signal=stub('grid_signal.inspect','open_prompt')
        stub('grid_prize.words',[])
        stub('grid_prize.same_spot',True)
        stub('grid_prize.exploring',True)
        stub('chest_run.icon_rows',[])
        stub('grid_grip.fix',self.f)
        self.prompt=self.enterContext(patch('grid_signal.prompt',side_effect=lambda *a:None if self.sent else ('开启宝箱',(1100,540))))
        self.toast=stub('chest_run.toast',dict(晶体=10,盎司=2000))
        self.ocr=stub('oksp_receipt.cross_check',dict(conflict=False))
        self.d=dict(grid=m.id,chest=b.id,instance=41,link=501,revision=st.REV,chart=platform.DIGEST,
                    index=scout._INDEX,phase='approach',source='original',ticket='previous',last=[200,203.6],
                    steps=1,action=None,stalls=0)
        prize.write(self.d)

    def go(self,ticket='one'):
        return prize.run(self.c,self.at,self.m,ticket)

    def test_preview_no_side_effects_or_ordinary_promotion(self):
        with patch('silver_api.launch',side_effect=AssertionError):
            p=api.process(self.at,'GridRun',dict(id=self.m.id),threading.Event(),False,None)
            self.assertEqual((p['inputs'],p['chest']),(0,self.b.id))
            self.assertRaises(PermissionError,api.process,self.at,'GridRun',dict(id=self.m.id,commit=True),threading.Event(),False,None)
        self.assertFalse(ch.eligible(self.b))
        self.assertNotIn(self.b,ch.pool(self.at,[],False))
        self.assertFalse(st.progress())
        self.assertRaises(ValueError,api.prepare,self.at,'GridRun',dict(id=self.m.id,claim=True))

    def test_one_f_proof_and_repeat_audit(self):
        st.mark('BX0101','待核验')
        self.go()
        self.assertTrue(prize.complete(self.m.id,'one'))
        self.assertEqual(atlas_job.outcome('gridrun',self.m.id,'one'),'结束')
        self.c.grab.side_effect=AssertionError
        self.go('two')
        self.assertTrue(prize.complete(self.m.id,'two'))
        self.assertFalse(prize.complete(self.m.id,'one'))
        self.assertEqual(collection.load('开箱记录')[self.b.id]['ticket'],'one')
        self.assertEqual(st.progress(),{self.m.id:'已确认',self.b.id:'已确认','BX0101':'待核验'})
        self.c.tap.assert_called_once_with('F')
        self.assertFalse((self.world/'宝箱巡查.json').exists())
        self.assertFalse((self.world/'跨区收集.json').exists())

    def test_interrupt_on_f_never_reissues(self):
        self.c.tap.side_effect=Stop('F9')
        with self.assertRaises(Stop):self.go()
        self.assertEqual(atlas_job.outcome('gridrun',self.m.id,'one'),'待核验')
        with self.assertRaises(Stop):self.go('two')
        self.c.tap.assert_called_once()
        self.assertNotIn(self.m.id,st.progress())

    def test_after_capture_restore_uses_original_ticket(self):
        with patch('grid_prize.settle',side_effect=Stop('F9')):
            with self.assertRaises(Stop):self.go()
        self.c.grab.side_effect=AssertionError
        self.go('two')
        self.assertTrue(prize.complete(self.m.id,'two'))
        self.assertEqual(collection.load('开箱记录')[self.b.id]['ticket'],'one')
        self.c.tap.assert_called_once()

    def test_reject_different_ticket(self):
        with patch('grid_prize.settle',side_effect=Stop('F9')):
            with self.assertRaises(Stop):self.go()
        prize.write(dict(prize.read(self.m.id),issued='wrong'))
        with self.assertRaises(Stop):self.go('two')
        self.c.tap.assert_called_once()
        self.assertFalse(collection.load('开箱记录'))

    def test_same_frame_or_conflicting_reward_not_success(self):
        frames=[self.c.grab()]*10
        self.sent=True
        with patch('chest_run.receipt_frames',return_value=frames):
            with self.assertRaises(Stop):prize.receipt(self.b,'sample')
        self.sent=False
        self.ocr.return_value=dict(conflict=True)
        with self.assertRaises(Stop):self.go()
        self.assertFalse(prize.complete(self.m.id,'one'))
        self.assertNotIn(self.m.id,st.progress())

    def test_still_open_on_final_frame(self):
        self.prompt.side_effect=None
        self.prompt.return_value=('开启宝箱',(1100,540))
        with self.assertRaises(Stop):self.go()
        self.assertEqual(st.progress()[self.b.id],'操作待定')
        self.assertFalse(collection.load('开箱记录'))

    def test_ui_changes_between_reservation_and_tap(self):
        self.prompt.side_effect=[('开启宝箱',(1100,540))]*2+[None,None]
        with self.assertRaises(Stop):self.go()
        with self.assertRaises(Stop):self.go('two')
        self.c.tap.assert_not_called()

    def test_active_barrier_or_cost_conflict(self):
        for status in ['barrier_active','transition','conflict','unknown_interface']:
            self.signal.return_value=status
            with self.assertRaises(Stop):self.go()
        self.c.tap.assert_not_called()
        self.c.walk.assert_not_called()

    def test_existing_or_ambiguous_reward_prevents_movement(self):
        self.at.db['BX0199']=replace(self.b,id='BX0199',x=205)
        with self.assertRaises(Stop):self.go()
        del self.at.db['BX0199']
        st.write_json(self.world/'开箱记录.json',{self.b.id:{'ticket':'old'}})
        with self.assertRaises(Stop):self.go()
        self.c.begin.assert_not_called()

    def test_only_verified_lip_has_special_step(self):
        self.assertFalse(carry.traversable(2142,5766,None))
        self.assertFalse(carry.traversable(2141,5766,platform.lip))
        self.assertFalse(carry.traversable(2142,5767,platform.lip))
        self.assertTrue(carry.traversable(2142,5766,platform.lip))
        self.assertTrue(carry.traversable(5766,2142,platform.lip))
