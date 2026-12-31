"""Opt-in electric puzzles inside an otherwise ordinary collection journal."""
import threading
from unittest import TestCase
from unittest.mock import patch
import atlas_job
import atlas_store as st
import chest_run as ch
import collection as co
from client import Stop
import grid_batch as batch
import grid_prize as prize
import silver_api as api
import test_grid_prize as fixture


class TestPuzzleStop(TestCase):
    def setUp(self):
        self.s=s=fixture.TestPrize('test_one_f_proof_and_repeat_audit')
        self.addCleanup(s.doCleanups)
        s.setUp()
        self.at=s.at
        self.enterContext(patch('chest_run.position',return_value=s.f))
        self.d=d=dict(goal=1,ids=[],safes=False,all_mode=True,opened=[],skipped={},phase='寻路',
                      target=s.b.id,uncertain=[],reroutes=0,ticket='original')
        self.pair=prize.validate(self.at,s.m)[0]
        d['grid_leg']=dict(grid=s.m.id,stage='puzzle',pickup='original',digest=batch.marker(s.m,self.pair,d))
        ch.save_report(d)

    def resume(self,ticket='resume'):
        return co.run(self.s.c,self.at,1,False,ticket,streets=True,grids=True)

    def test_one_receipt_one_chest(self):
        self.resume()
        d=co.report('resume')
        self.assertEqual(d['opened'],[self.s.b.id])
        self.assertEqual(d['grid_result']['grid'],self.s.m.id)
        self.assertNotIn('grid_leg',d)
        self.assertEqual(atlas_job.outcome('collect','-','resume'),'结束')
        self.assertTrue(co.verified_batch(d,1))
        self.s.c.tap.assert_called_once_with('F')
        self.assertFalse(ch.eligible(self.s.b))

    def test_unrelated_core(self):
        self.d['grid_leg']['pickup']='foreign'
        ch.save_report(self.d)
        self.assertRaises(Stop,self.resume)
        self.s.c.begin.assert_not_called()

    def test_event_evidence_required(self):
        self.resume()
        d=co.report('resume')
        self.assertTrue(co.verified_batch(d,1))
        d['grid_result']['issued']='other'
        self.assertFalse(co.verified_batch(d,1))

    def test_no_opt_in_no_input(self):
        self.assertRaises(Stop,co.run,self.s.c,self.at,1,False,'other',streets=True)
        self.assertRaises(Stop,co.run,self.s.c,self.at,1,False,'other',grids=True)
        self.assertRaises(Stop,ch.resume_report,self.at,1,[],'other')
        self.s.c.begin.assert_not_called()
        self.assertEqual(co.load('宝箱巡查'),self.d)

    def test_other_count_does_not_replace_owner(self):
        self.assertRaises(Stop,co.run,self.s.c,self.at,2,False,'other',streets=True,grids=True)
        self.s.c.begin.assert_not_called()
        self.assertEqual(co.load('宝箱巡查'),self.d)

    def test_pending_without_archive_never_represses(self):
        with patch('chest_run.capture_receipt',side_effect=Stop('F9')):
            self.assertRaisesRegex(Stop,'F9',self.resume)
        self.assertEqual(atlas_job.outcome('collect','-','resume',Stop()),'待核验')
        self.assertRaises(Stop,self.resume,'again')
        self.assertEqual(st.progress()[self.s.b.id],'操作待定')
        self.s.c.tap.assert_called_once_with('F')
        self.assertFalse(co.verified_batch(co.report('again'),1))

    def test_replay_original_ticket_after_receipt(self):
        archive=ch.capture_receipt
        def interrupt(*args,**kw):
            archive(*args,**kw)
            raise Stop('F9')
        with patch('chest_run.capture_receipt',side_effect=interrupt):
            self.assertRaisesRegex(Stop,'F9',self.resume)
        self.s.c.grab.side_effect=AssertionError('no new camera action')
        self.resume('again')
        d=co.report('again')
        self.assertEqual(d['receipt_tickets'][self.s.b.id],'resume')
        self.assertTrue(co.verified_batch(d,1))
        self.s.c.tap.assert_called_once_with('F')

    def test_unrelated_pending_blocks(self):
        st.mark('BX0101','待核验')
        self.assertRaises(Stop,self.resume)
        self.s.c.tap.assert_not_called()

    def test_held_zone_or_proximity_excludes_puzzle(self):
        m,b=self.s.m,self.s.b
        self.assertFalse(batch.permitted(self.at,m,b,dict(zones=[m.zone],held=[])))
        self.assertFalse(batch.permitted(self.at,m,b,dict(zones=[],held=[m.id])))

    def test_changed_reservation_not_accepted(self):
        with patch('chest_run.capture_receipt',side_effect=Stop('F9')):
            self.assertRaisesRegex(Stop,'F9',self.resume)
        d=co.report('resume')
        d['grid_leg']['issued']='another'
        ch.save_report(d)
        self.assertRaises(Stop,self.resume,'again')
        self.s.c.tap.assert_called_once_with('F')

    def test_context_digest(self):
        self.d['grid_leg']['digest']='other'
        ch.save_report(self.d)
        self.assertRaises(Stop,self.resume)
        self.s.c.begin.assert_not_called()

    def test_defaults_and_worker(self):
        params=dict(count=1,travel=True,grids=True)
        def request(**kw):
            return api.process(self.at,'CollectAll',dict(params,**kw),threading.Event(),False,None)
        for bad in (None,1,'yes'):self.assertRaises(ValueError,request,grids=bad)
        self.assertRaises(ValueError,request,travel=False)
        self.assertRaises(ValueError,request,safes=True)
        self.assertRaises(PermissionError,request,commit=True)
        with patch('city_chest.preview',return_value={}):
            self.assertEqual(request()['grid_candidates'][0]['chest'],self.s.b.id)
        args=[1,False,dict(travel=True,grids=True)]
        self.assertEqual(atlas_job.movement_options('collect',args),(False,True,True))
        self.assertEqual(args,[1,False])
        for op in ('chests','gatherroute','river'):
            self.assertRaises(Stop,atlas_job.movement_options,op,[dict(travel=True,grids=True)])
        self.assertRaises(Stop,atlas_job.movement_options,'collect',[dict(grids=True)])
