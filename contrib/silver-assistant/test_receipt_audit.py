"""The read-only chest receipt path must not move, credit, or repeat a press."""
import json,threading
from unittest.mock import patch
import numpy as np
from atlas_store import mark,progress,write_json
from test_map_fixture import MapCase
from silver_api import prepare,process
from client import Stop
import chest_run as ch

ROW={'晶体':5,'盎司':1000}

class ReceiptTests(MapCase):
    def setUp(self):
        super().setUp()
        self.key='BX0101'
        self.m=self.at.db[self.key]
        self.d=ch.resume_report(self.at,1,[self.key],'old')
        self.d['pending']=self.key
        write_json(ch.STATE,self.d)
        mark(self.key,'待核验')
        folder=self.world/'开箱凭据'
        folder.mkdir()
        self.file=folder/(self.key+'.npz')
        self.log=self.world/'开箱记录.json'
        self.capture()

    def capture(self,ticket='old'):
        np.savez_compressed(self.file,ticket=ticket,right=np.zeros((4,545,377,3),np.uint8),
                            prompt=np.zeros((4,332,575,3),np.uint8))

    def result(self,rows,prompt=None):
        before={p:p.read_bytes() for p in self.world.rglob('*') if p.is_file()}
        with patch('silver_api.launch') as launch,patch.object(ch,'toast',side_effect=rows), \
             patch.object(ch,'read_prompt',return_value=prompt):
            data=process(self.at,'ChestProof',dict(id=self.key),threading.Event(),False,None)
            launch.assert_not_called()
        after={p:p.read_bytes() for p in self.world.rglob('*') if p.is_file()}
        self.assertEqual(before,after)
        self.assertTrue(data['read_only'])
        return data

    def test_not_a_control_task(self):
        for value in ({'id':self.key,'commit':True},{'id':'../'},{'id':'LK0001'},{'id':[]},{}):
            with self.assertRaises(ValueError):prepare(self.at,'ChestProof',value)

    def test_read_only_does_not_close_pending(self):
        data=self.result([{},ROW,ROW,{}])
        self.assertEqual(data['stage'],'结束')
        self.assertEqual(data['quantity_frames'],2)
        self.assertEqual(data['reward'],ROW)
        self.assertEqual(progress()[self.key],'待核验')
        self.assertFalse(data['recorded'])

    def test_no_vote_or_mismatched_vote(self):
        for rows,prompt in [([{}]*4,None),([{},ROW,{},{}],None),([ROW]*4,True),
                            ([ROW,ROW,{},dict(ROW,晶体=7)],None),([ROW,{'无奖励栏':1},ROW,ROW],None)]:
            out=self.result(rows,prompt)
            self.assertEqual(out['reward'],{})
            self.assertEqual(out['stage'],'待核验')
            self.assertEqual(out['frames'],4)

    def test_old_crops_and_missing_crops(self):
        self.capture('wrong')
        self.assertFalse(self.result([])['linked'])
        self.file.unlink()
        self.assertFalse(self.result([])['linked'])

    def test_replay_once_after_crash_between_receipt_and_progress(self):
        previous={'ticket':'old','at':732,**ROW}
        write_json(self.log,{self.key:previous})
        with patch.object(ch,'toast',side_effect=[ROW]*4) as read,patch.object(ch,'read_prompt',return_value=None):
            self.assertTrue(ch.replay(self.m,self.d))
            self.assertEqual(read.call_count,4)
        self.assertEqual(json.loads(self.log.read_text('utf8'))[self.key],previous)
        self.assertEqual(self.d['opened'],[self.key])
        self.assertEqual(progress()[self.key],'已确认')
        self.assertTrue(self.result([ROW]*4)['recorded'])

    def test_conflicting_prior_credit_is_never_overwritten(self):
        for previous in (dict(ROW,ticket='different'),dict(ROW,ticket='old',晶体=9)):
            write_json(self.log,{self.key:previous})
            before=self.log.read_bytes()
            self.assertEqual(self.result([ROW]*4)['stage'],'待核验')
            with patch.object(ch,'toast',return_value=ROW),patch.object(ch,'read_prompt',return_value=None):
                with self.assertRaises(Stop):ch.replay(self.m,self.d)
            self.assertEqual(self.log.read_bytes(),before)
            self.assertFalse(self.d['opened'])
            self.assertEqual(progress()[self.key],'待核验')
