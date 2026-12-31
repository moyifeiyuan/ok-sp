"""Old inconclusive receipts stay intact. All maps, frames, inputs and wallet entries here are synthetic."""
from dataclasses import replace
import os
import threading
import time
from unittest.mock import Mock, patch

import numpy as np

import atlas_job
import atlas_store as st
import chest_hook
import chest_run as ch
import collection as co
import silver_api as api
from client import Stop
from test_map_fixture import MapCase


class HoldTests(MapCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(st,'REV','fixture'))
        db=self.at.db
        self.m=db['BX0103']=replace(db['BX0103'],zone='新区',unlock_marker=False)
        db['BX0102']=replace(db['BX0102'],zone='北区')
        self.tick=int(time.time())-120
        self.root=self.world/'开箱凭据'
        self.root.mkdir()
        self.old=dict(ticket='a'*32,goal=1,ids=[],phase='核对奖励',opened=[],
                      pending='BX0101',pending_at=self.tick-5,target='BX0101')
        self.safe=dict(ticket='b'*32,phase='待核验',target='LK0001',step=2,reason='未知')
        self.other=self.world/'锁箱任务.json'
        self.path=self.world/'跨区收集.json'
        self.ticket='d'*32
        self.row=dict(ticket='c'*32,证据='双帧奖励回执',晶体=5,盎司=1000,at=self.tick+50)
        for path,data in [(ch.STATE,self.old),(self.other,self.safe)]:
            st.write_json(path,data)
            os.utime(path,(self.tick,self.tick))
            st.mark(data['target'],'待核验')
        st.write_json(self.world/'开箱记录.json',{'BX0102':self.row})
        st.mark('BX0102','已确认')
        self.make('BX0101',self.old['ticket'],0)
        self.make('BX0102',self.row['ticket'],51)
        self.client=Mock(cancel=threading.Event())
        self.anchor=self.enterContext(patch.object(ch,'toast',return_value={'晶体':5,'盎司':1000}))
        self.enterContext(patch('oksp_receipt.cross_check',return_value={'conflict':False}))
        self.enterContext(patch.object(ch,'read_prompt',return_value=None))
        self.client.grab.return_value=np.zeros((1080,1920,3),np.uint8)
        self.fixed=self.history()

    def history(self):
        return [p.read_bytes() for p in (ch.STATE,self.other,self.root/'BX0101.npz',self.root/'BX0102.npz')]

    def make(self,key,ticket,delta,vary=True):
        path=self.root/(key+'.npz')
        right=np.zeros((4,545,377,3),np.uint8)
        if vary:right[1,1,1]=77
        np.savez_compressed(path,ticket=ticket,right=right,prompt=np.zeros((4,332,575,3),np.uint8))
        os.utime(path,(self.tick+delta,self.tick+delta))

    def preview(self,**p):
        return api.process(self.at,'CollectAll',dict(count=1,**p),threading.Event(),False,None)

    def support(self):
        f=ch.point(self.m.x-6,self.m.y)
        for func,value in [('exploring',True),('icon_rows',{}),('position',f),('travel',f),
                           ('opening',True),('proof',{'晶体':5,'盎司':100}),('read_prompt',None)]:
            self.enterContext(patch.object(ch,func,return_value=value))

    def start(self,**kwargs):
        return co.run(self.client,self.at,1,False,self.ticket,**kwargs)

    def test_anchor_ocr_conflict_blocks_before_game_or_report(self):
        self.anchor.return_value={'晶体':6,'盎司':1000}
        self.assertTrue(self.preview()['can_start'])
        self.assertRaisesRegex(Stop,'回放未通过',self.start)
        self.client.begin.assert_not_called()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.fixed,self.history())

    def test_preview_does_not_change_history_or_permit_locks(self):
        with patch.object(api,'launch') as launch:
            p=self.preview()
            self.assertTrue(p['can_start'],p['blocked_reason'])
            self.assertEqual(p['deferred_zones'],['测试区'])
            self.assertEqual(p['pending'],['BX0101','LK0001'])
            self.assertEqual(p['isolation']['anchor'],'BX0102')
            self.assertEqual([m['id'] for m in p['automatic']],[self.m.id])
            self.assertFalse(self.preview(safes=True)['can_start'])
            self.assertRaises(Stop,chest_hook.preflight)
            self.assertRaises(PermissionError,self.preview,commit=True)
            launch.assert_not_called()
        self.assertFalse(self.path.exists())
        self.assertEqual(self.fixed,self.history())

    def test_cannot_use_missing_duplicate_wrong_or_earlier_frames(self):
        for ticket,stamp,vary in [('z'*32,51,True),('c'*32,51,False),('c'*32,-1,True)]:
            self.make('BX0102',ticket,stamp,vary)
            self.assertFalse(self.preview()['can_start'])
        self.make('BX0102','c'*32,51)
        (self.root/'BX0101.npz').unlink()
        self.assertFalse(self.preview()['can_start'])

    def test_empty_or_malformed_shadow_never_overwrites_history(self):
        for data in ({},{'phase':'暂停','ticket':'x'*32,'isolation':True}):
            st.write_json(self.path,data)
            raw=self.path.read_bytes()
            self.assertFalse(self.preview()['can_start'])
            self.assertRaises(Stop,self.start)
            self.assertEqual(self.path.read_bytes(),raw)
        self.client.begin.assert_not_called()
        self.assertEqual(self.fixed,self.history())

    def test_fresh_progress_or_later_lock_requires_review(self):
        st.mark('BX0101','操作待定')
        self.assertFalse(self.preview()['can_start'])
        st.mark('BX0101','待核验')
        os.utime(self.other,None)
        self.assertFalse(self.preview()['can_start'])

    def test_aliases_wrong_floor_and_orphan_evidence_are_excluded(self):
        info=self.preview()['isolation']
        for change in [dict(zone='测试区'),dict(x=300,y=206),dict(unlock_marker=True),dict(z=None),
                       dict(floor='indoor'),dict(access='steps'),dict(item='chest_gold')]:
            self.assertFalse(co.hold.permitted(self.at,replace(self.m,**change),info))
        self.at.db['alias']=replace(self.m,id='alias',x=self.m.x+15)
        self.assertFalse(self.preview()['can_start'])
        del self.at.db['alias']
        self.make(self.m.id,'z'*32,60)
        self.assertFalse(self.preview()['can_start'])

    def test_scope_pinned_between_preview_worker_and_input(self):
        plan=self.preview(hooks=True)
        args=co.launch_args(plan,True)
        self.assertEqual(co.binding(args,self.at),(True,plan['isolation']))
        self.assertRaises(Stop,co.binding,args[:3],self.at)
        self.assertRaises(Stop,co.binding,args[:3]+['0'*64],self.at)
        self.assertRaises(Stop,self.start,expected=None)
        self.client.begin.assert_not_called()
        self.client.begin.side_effect=lambda:st.mark('BX0104','操作待定')
        self.assertRaises(Stop,self.start)
        self.assertFalse(self.path.exists())
        self.client.tap.assert_not_called()

    def test_stop_with_other_rewards_or_non_field_ui(self):
        self.support()
        ch.icon_rows.return_value={'晶体':275}
        self.assertRaises(Stop,self.start)
        ch.icon_rows.return_value={}
        ch.exploring.return_value=False
        self.assertRaises(Stop,self.start)
        self.assertFalse(self.path.exists())
        ch.travel.assert_not_called()
        self.client.tap.assert_not_called()

    def test_new_blocker_during_final_prompt_prevents_f(self):
        self.support()
        def change(*args):
            st.mark('BX0104','待核验')
            return True
        ch.opening.side_effect=change
        self.assertRaises(Stop,self.start)
        self.client.tap.assert_not_called()
        self.assertEqual(self.fixed,self.history())
        self.assertFalse(self.preview()['can_start'])

    def test_interrupt_after_input_never_replays(self):
        self.support()
        self.client.tap.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.start)
        self.assertEqual(co.report(self.ticket)['pending'],self.m.id)
        self.assertEqual(atlas_job.outcome('collect','-',self.ticket),'待核验')
        self.assertFalse(self.preview()['can_start'])
        self.assertIn(self.m.id,self.preview()['pending'])
        self.assertRaises(Stop,self.start)
        self.assertRaises(Stop,ch.collect,self.client,self.at,1,[],'e'*32)
        self.client.tap.assert_called_once_with('F')
        self.assertEqual(self.fixed,self.history())

    def test_resume_before_interaction_and_distinguish_hook_intent(self):
        self.support()
        ch.travel.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.start,hooks=True)
        self.assertFalse(self.preview()['can_start'])
        self.assertTrue(self.preview(hooks=True)['can_start'])
        d=co.report(self.ticket)
        d['hook_leg']=dict(stage='issued',target=self.m.id,source=self.ticket)
        ch.checkpoint(d)
        co.recheck(self.at,d,self.m,issuing=True)
        self.assertRaises(Stop,co.recheck,self.at,d,self.m)
        self.assertFalse(self.preview(hooks=True)['can_start'])
        self.assertRaises(Stop,self.start,hooks=True)
        self.client.tap.assert_not_called()
        self.assertEqual(self.fixed,self.history())

    def test_success_only_counts_new_batch_and_keeps_previous_pending(self):
        self.support()
        def launch(op,key,points):
            self.assertEqual(op,'collect')
            hooks,scope=co.binding(points,self.at)
            self.start(hooks=hooks,expected=scope)
            st.write_json(api.STATE,dict(ticket=self.ticket,stage=atlas_job.outcome(op,key,self.ticket),result='完成'))
            return self.ticket,Mock()
        with patch.object(api,'launch',side_effect=launch),patch.object(api.win32event,'WaitForSingleObject',return_value=0):
            result=api.process(self.at,'CollectAll',dict(count=1,commit=True),threading.Event(),True,None)
        self.assertTrue(result['batch_complete'])
        self.assertFalse(result['goal_met'])
        self.assertEqual(result['stage'],'待核验')
        self.assertEqual(result['prior_pending'],['BX0101','LK0001'])
        self.assertEqual(co.report(self.ticket)['opened'],[self.m.id])
        self.assertEqual(co.report('a'*32),self.old)
        self.assertEqual(co.load('开箱记录')['BX0102'],self.row)
        self.assertEqual(st.progress()[self.m.id],'已确认')
        self.client.tap.assert_called_once_with('F')
        self.assertEqual(self.fixed,self.history())

    def test_resumes_second_box_with_both_receipts_and_no_repeated_first_input(self):
        self.support()
        second=replace(self.m,id='BX0110',x=self.m.x+70)
        self.at.db[second.id]=second
        def trip(c,m,f,d):
            if m.id==second.id:raise Stop('F9')
            return ch.point(m.x,m.y)
        ch.travel.side_effect=trip
        self.assertRaisesRegex(Stop,'F9',co.run,self.client,self.at,2,False,self.ticket)
        self.assertEqual(co.report(self.ticket)['opened'],[self.m.id])
        self.assertFalse(self.preview()['can_start'])
        log=co.load('开箱记录')
        log[self.m.id]['晶体']+=1
        st.write_json(self.world/'开箱记录.json',log)
        self.assertFalse(co.snapshot(self.at,2)['can_start'])
        self.assertRaises(Stop,co.run,self.client,self.at,2,False,'e'*32)
        log[self.m.id]['晶体']-=1
        st.write_json(self.world/'开箱记录.json',log)
        ch.travel.side_effect=None
        result=co.run(self.client,self.at,2,False,'e'*32)
        self.assertIn('2/2',result)
        report=co.report('e'*32)
        self.assertEqual(report['receipt_tickets'],{self.m.id:self.ticket,second.id:'e'*32})
        self.assertTrue(co.verified_batch(report,2))
        self.assertEqual(self.client.tap.call_count,2)
        self.assertEqual(self.fixed,self.history())

    def test_unverified_batch_is_a_new_blocker_and_read_only_audit_uses_its_ticket(self):
        self.support()
        ch.proof.return_value=None
        self.assertRaises(Stop,self.start)
        self.assertFalse(self.preview()['can_start'])
        with patch.object(ch,'toast',return_value={}),patch('oksp_receipt.cross_check',return_value={'conflict':False}):
            for m,n in [(self.m,10),(self.at.db['BX0101'],4)]:
                data=ch.audit(m,threading.Event())
                self.assertTrue(data['linked'])
                self.assertEqual(data['frames'],n)
        self.assertEqual(self.fixed,self.history())
