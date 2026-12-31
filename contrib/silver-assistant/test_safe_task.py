"""Offline puzzle tests. All images, markers and inputs are synthetic."""
import json,threading
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np
import safe_reels as sr
from client import Stop
from vision import Word,Page
import atlas_store as store
import chest_run as ch
import safe_task as s
import safe_clues,point_import as pi
import silver_api,atlas_job,atlas_guide
from test_map_fixture import MapCase

class SafeTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id='SP1',code='0027')
        self.at.db['SP1']=self.m
        self.c=Mock()
        self.enterContext(patch.object(s,'prompt',return_value=None))
        self.enterContext(patch('atlas_store.REV',safe_clues.REVISION))
        self.enterContext(patch('point_import.load_clues',return_value={'SP1':'0027'}))
    def test_import_and_leading_zeroes(self):
        raw=b'id,type_id,status,layer,hint\n1,5,verified,surface,Code 0027\n2,5,verified,surface,1234 or 9999\n3,5,site,surface,3456\n4,5,verified,sewer,4567\n5,2,verified,surface,Roof 4567\n6,5,verified,surface,12345\n'
        self.assertEqual(json.loads(pi._clues(raw)),{'SP1':'0027'})
        self.assertEqual(json.loads(pi._access(raw)),{'SP5':'roof'})
        with patch('point_import.maps.BASE',self.tmp):
            p=self.tmp/'sp_points'
            p.mkdir()
            (p/'access.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):pi.load_access()
    def test_skip_high_default_only(self):
        high=replace(self.at.db['BX0101'],access='roof')
        self.at.db[high.id]=high
        f=ch.point(high.x,high.y)
        self.assertNotIn(high,ch.candidates(self.at,[],{},f))
        self.assertEqual(ch.candidates(self.at,[high.id],{},f),[high])
    def test_pair_not_proof(self):
        gate=self.at.db['GT0001']
        box=replace(self.at.db['UN0001'],x=gate.x,y=gate.y)
        self.at.db[box.id]=box
        info=atlas_guide.details(self.at,gate,{})
        self.assertFalse(info['coincident_chests'][0]['confirmed'])
        self.assertFalse(ch.eligible(box))
        self.assertFalse(info['auto_solve'])
    def test_preview_control(self):
        with patch('silver_api.launch') as go:
            data=silver_api.process(self.at,'Safe',dict(id='SP1'),threading.Event(),False,None)
            self.assertTrue(data['experimental'] and data['preview'])
            self.assertEqual(data['puzzle']['code'],'0027')
            with self.assertRaises(PermissionError):
                silver_api.process(self.at,'Safe',dict(id='SP1',commit=True),threading.Event(),False,None)
            for p in [dict(id='SP1',code='9999'),dict(id='LK0001'),dict(id='GT0001'),dict(id='LK0002')]:
                with self.assertRaises(ValueError):silver_api.prepare(self.at,'Safe',p)
            go.assert_not_called()
        for key,value in [('uncertain',True),('code','0100'),('floor','indoor')]:
            with self.assertRaises(ValueError):s.validate(replace(self.m,**{key:value}))
        with patch('atlas_store.REV','stale'):
            with self.assertRaises(ValueError):s.validate(self.m)
    def test_visual_guards(self):
        frame=np.zeros((1080,1920,3),np.uint8)
        items=[Word('切换',1750,990),Word('AD',1710,990),Word('选择密码',1812,947)]
        votes=[('0009',.8)]*4
        with patch('safe_task.exploring',return_value=False),patch.object(sr,'words',return_value=items),patch.object(sr,'readings',return_value=votes):
            self.assertIsNone(s.read(frame))
            frame[458:654,851:863,1]=222
            self.assertEqual(s.read(frame),s.Reels('0009',1))
            votes.append(('9009',.7))
            self.assertIsNone(s.read(frame))
            votes.pop()
            items.append(Word('购买',1750,900))
            with self.assertRaises(Stop):s.read(frame)
            items.pop()
            frame[458:654,604:616,1]=222
            self.assertIsNone(s.read(frame))
    def test_distance_is_only_accepted_after_exact_label(self):
        # The icon scores are supplied by the fixture. No private game template is read.
        source=self.enterContext(patch('numpy.load'))
        source.return_value.__enter__.return_value={'key':object(),'label':object()}
        frame=np.zeros((332,575,3),np.uint8)
        for label,accepted in [('保险箱338m',True),('保险箱',True),('保m',False),('保险箱8元',False),('其他保险箱',False)]:
            with patch.object(ch,'words',return_value=[Word(label,211,151)]),patch.object(ch,'score',return_value=.98):
                self.assertEqual(bool(ch.key_prompt(frame,('保险箱',),1.6,allow_distance=True)),accepted)
                self.assertEqual(bool(ch.key_prompt(frame,('保险箱',),1.6)),label=='保险箱')
    def test_entrance_below_marker(self):
        path=self.world/'锁箱入口'/'SP1.json'
        store.write_json(path,[[100,294],[64,283],[75,251]])
        self.assertEqual(len(s.entrance(self.m)),3)
        for bad in ([[80,250],[180,250]],[[85,274],[90,250]],[[80,250],[True,60]]):
            store.write_json(path,bad)
            with self.assertRaises(Stop):s.entrance(self.m)
    def test_skip_walking_when_already_at_prompt(self):
        with patch.object(s,'prompt',return_value=True),patch.object(ch,'approach_puzzle') as move,patch.object(ch,'position',return_value=ch.point(81,250)):
            s.approach(self.c,self.at,self.m,'sample')
            move.assert_not_called()
    def test_capture_complete_before_ocr(self):
        seen=[]
        c=Mock()
        c.grab.side_effect=lambda:seen.append(len(seen)) or seen[-1]
        reward={'晶体':20,'盎司':4000}
        def modal(i):
            self.assertEqual(len(seen),18)
            return reward if 13<=i<=15 else None
        save=Mock()
        with patch.object(s,'winnings',side_effect=modal):
            self.assertEqual(s.verify(c,archive=save),reward)
        save.assert_called_once_with(list(range(18)))

    def test_archive_has_only_crops_and_metadata(self):
        frames=[np.zeros((1080,1920,3),np.uint8) for _ in range(2)]
        frames[0][499,784,1]=100
        frames[1][299,1850,1]=255
        with patch.object(s,'exploring',side_effect=[False,True]):
            s.preserve(frames,'SP1','ticket')
        with np.load(self.world/'开箱凭据'/'SP1-锁箱.npz',allow_pickle=False) as f:
            self.assertEqual(set(f.files),{'target','ticket','field','right','modal'})
            self.assertEqual(f['field'].tolist(),[False,True])
            self.assertEqual(f['modal'].shape,(2,465,858,3))
            self.assertEqual(f['right'].shape,(2,545,377,3))
            self.assertEqual(int(f['modal'][0].max()),100)
            self.assertEqual(int(f['right'][1].max()),255)
        with self.assertRaises(Stop):s.preserve(frames,'../..','ticket')

    def test_conflicting_late_modal_and_disappearance(self):
        a={'晶体':20,'盎司':4000}
        for last in ([a,a,{},a],[a,a,{'晶体':30,'盎司':4000}]):
            with patch.object(s,'winnings',side_effect=[None]*(18-len(last))+last):
                self.assertIsNone(s.verify(self.c))

    def test_modal_requires_agreement(self):
        evidence={'晶体':20,'盎司':4000}
        with patch.object(s,'winnings',side_effect=[None,None,evidence,evidence,None,None]+[None]*12):
            self.assertEqual(s.verify(self.c),evidence)
        with patch.object(s,'winnings',side_effect=[None,None,evidence,None,None,None]+[None]*12):
            self.assertIsNone(s.verify(self.c))
    def test_both_orientations_and_early_reward(self):
        for sign in (1,-1):
            for start,k in [('0000',0),('1901',3),('0028',3),('0357',0),('9708',2)]:
                c=Mock()
                state=s.Reels(start,k)
                def tap(key,duration):
                    nonlocal state
                    state=s.after(state,key,sign)
                    self.assertIn(state.cursor,range(4))
                c.tap.side_effect=tap
                def read(_):return state if state.digits!='0027' else None
                with patch.object(s,'read',side_effect=read),patch.object(s,'verify',return_value={'晶体':5}):
                    self.assertTrue(s.turn(c,'0027',Mock()))
                self.assertEqual(state.digits,'0027')
                self.assertLessEqual(c.tap.call_count,28)
    def test_missed_key_and_stale_frame(self):
        for reads,count in [([s.Reels('0000',0)]*5,1),([s.Reels('0000',0)]*2+[None],0),([None,None],0)]:
            c=Mock()
            with patch.object(s,'read',side_effect=reads):
                with self.assertRaises(Stop):s.turn(c,'0027',Mock())
            self.assertEqual(c.tap.call_count,count)
    def test_no_dial_no_replay(self):
        with patch.object(ch,'approach_puzzle'),patch.object(ch,'position',return_value=ch.point(90,250)),patch.object(ch,'opening',return_value=True),patch.object(s,'read',return_value=None):
            with self.assertRaises(Stop):s.run(self.c,self.at,self.m,'sample')
            with self.assertRaises(Stop):s.run(self.c,self.at,self.m,'next')
            self.c.tap.assert_called_once_with('F')
            self.assertEqual(store.progress()['SP1'],'待核验')
            self.assertEqual(atlas_job.outcome('safe','SP1','sample'),'待核验')
    def test_no_prompt_no_press(self):
        with patch.object(ch,'approach_puzzle'),patch.object(ch,'position',return_value=ch.point(90,250)),patch.object(ch,'opening',return_value=False):
            s.run(self.c,self.at,self.m,'sample')
            self.c.tap.assert_not_called()
            self.assertEqual(atlas_job.outcome('safe','SP1','sample'),'目标未达')
    def test_receipt_cross_check(self):
        with patch.object(s,'winnings',side_effect=[['a','b'],['a','c'],['a','b']]*2):
            self.assertIsNone(s.verify(self.c))
        with patch.object(s,'winnings',return_value=None),patch.object(s,'exploring',return_value=False):
            self.assertIsNone(s.verify(self.c))
        with patch.object(ch,'approach_puzzle'),patch.object(ch,'position',return_value=ch.point(90,250)),patch.object(ch,'opening',return_value=True),patch.object(s,'turn',return_value={'晶体':5,'盎司':1000}):
            s.run(self.c,self.at,self.m,'sample')
            self.assertEqual(store.progress()['SP1'],'已确认')
            self.assertEqual(atlas_job.outcome('safe','SP1','sample'),'结束')
            with self.assertRaises(ValueError):silver_api.prepare(self.at,'Safe',dict(id='SP1',commit=True))
            self.c.tap.assert_called_once_with('F')
