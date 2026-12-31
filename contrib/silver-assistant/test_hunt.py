from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
import wolf_hunt as h
import silver_api as api
from atlas_job import outcome
from vision import Word
from client import Stop

T='1'*32
def row(name='完整的铁血爪牙',n=2,y=30):
    return [Word(name,50,y),Word('×'+str(n),129,y+1)]

class Hunt(TestCase):
    def setUp(self):
        path=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(h.store,'WORLD',path))
        self.enterContext(patch.object(h.ch,'DATA',path))
        self.enterContext(patch.object(api,'WORLD',path))
    def test_preview(self):
        with patch.object(api,'launch') as launch:
            self.assertTrue(api.process(None,'Hunt',{},Event(),True,print)['preview'])
            with self.assertRaises(PermissionError):api.process(None,'Hunt',{'commit':True},Event(),False,print)
            for p in ({'id':'SP1'},{'count':4},{'commit':1}):
                with self.assertRaises(ValueError):api.prepare(None,'Hunt',p)
            launch.assert_not_called()
    def test_entry_does_not_stop_behind_building(self):
        self.assertEqual(h.route(h.ch.point(3502,685)),h.ENTRY)
        self.assertEqual(h.route(h.ch.point(3509,705))[-4:],h.ENTRY)
        self.assertFalse(h.route(h.ch.point(3496,642)))
        self.assertEqual(h.route(h.ch.point(2264,665))[0],h.AVENUE[1])
        with self.assertRaises(Stop):h.route(h.ch.point(710,3000))
    def test_north(self):
        self.assertEqual(h.riverline(h.ch.point(3490,635))[-1],h.NORTH)
        self.assertFalse(h.riverline(h.ch.point(*h.NORTH)))
        with self.assertRaises(Stop):h.riverline(h.ch.point(2345,3355))
    def test_no_merge_across_rows(self):
        self.assertEqual(h.material([row(y=30),row(y=72)]),{})
        self.assertEqual(h.material([row(),row(n=3),row()]),{})
        self.assertEqual(h.material([row('铁血爪牙'),row('铁血爪牙')]),{})
        self.assertEqual(h.material([row(),row('劣质的铁血爪牙')]),{})
    def test_two_grades(self):
        a,b=h.CLAWS[:2]
        self.assertEqual(h.material([row(a,3)+row(b,1,72)]*3),{a:3,b:1})
        self.assertEqual(h.material([row(a,3)+row(a,3,72)]*3),{})
    def test_ticker(self):
        self.assertEqual(h.material([row('完整的铁血'),row('的铁血爪牙')]),{h.CLAWS[1]:2})
        self.assertEqual(h.material([row('珍稀的铁'),row('盎司')]),{})
        self.assertEqual(h.material([row('铁血爪牙')]+[[Word('完整的铁血爪牙×2',56,30,.60)]]),{})
    def test_status(self):
        j=h.Job(T)
        self.assertEqual(j.status(),'目标未达')
        for phase in ['active','receipt','unclear']:
            j.move(phase,'待核实')
            self.assertEqual(outcome('hunt','-',T,Stop('中断')),'待核验')
        j.move('verified','已核实',drops={h.CLAWS[0]:1})
        self.assertEqual(outcome('hunt','-',T),'结束')
        self.assertEqual(outcome('hunt','-','2'*32),'目标未达')
        c=Mock()
        self.assertEqual(h.run(c,T),'已核实')
        c.begin.assert_not_called()
    def test_unverified_never_attacks(self):
        c=Mock()
        c.grab.return_value=np.zeros((574,1890,3),np.uint8)
        with patch.object(h,'exploring',return_value=False),patch.object(h.ch,'hud',side_effect=[True,False]*30),patch.object(h.ash,'attack') as act:
            with self.assertRaises(Stop):h.combat(c,h.Job(T))
            act.assert_not_called()
    def test_two_frame_attack_and_return(self):
        c=Mock()
        c.grab.return_value=np.zeros((574,1890,3),np.uint8)
        j=h.Job(T)
        with patch.object(h,'exploring',side_effect=[False,False,True,True]),patch.object(h.ch,'hud',return_value=True),patch.object(h.ash,'attack') as act,patch.object(h,'read_batch',return_value={h.CLAWS[1]:1}):
            h.combat(c,j)
            act.assert_called_once()
            self.assertEqual(h.Job(T).status(),'结束')
    def test_retry_receipt_no_more_actions(self):
        j=h.Job(T)
        j.move('receipt','待核验')
        c=Mock()
        self.assertEqual(h.run(c,T),'待核验')
        self.assertEqual(c.mock_calls,[])
    def test_no_farm_loop(self):
        c=Mock()
        with patch.object(h,'navigate',return_value=h.ch.point(3495,641)) as nav,patch.object(h,'scout',return_value=False),patch.object(h,'combat') as combat:
            h.run(c,T)
            self.assertEqual(h.Job(T).data['phase'],'absent')
            self.assertEqual(nav.call_count,2)
            h.run(c,T)
            self.assertEqual(nav.call_count,2)
            combat.assert_not_called()

    def test_ticker_stream_bounded_scaled_and_detached(self):
        from threading import Lock
        src=object.__new__(h.WindowFrames)
        src.lock=Lock()
        t=h.Ticker()
        src.subscribe(t)
        with self.assertRaises(Stop):src.subscribe(h.Ticker())
        src.unsubscribe(h.Ticker())
        bgra=np.zeros((540,960,4),np.uint8)
        bgra[189:287,836:945,1]=207
        for i in range(100):src._sampler(bgra,i*.15)
        bgra[:]=0
        src._sampler(bgra,14.851)
        self.assertLessEqual(len(t.samples),88)
        self.assertTrue(76<len(t.tail())<=81)
        self.assertEqual(t.tail()[-1].shape,(196,218,3))
        self.assertTrue((t.tail()[-1][:,:,1]==207).all())
        src.unsubscribe(t)
        self.assertIsNone(src._sampler)
        t(bgra,40)
        self.assertEqual(len(t.tail()),1)

    def test_confirmed_frames_survive_blocking_attack_once(self):
        from threading import Lock
        c=Mock()
        c.grab.return_value=np.zeros((574,1890,3),np.uint8)
        c.frames=object.__new__(h.WindowFrames)
        c.frames.lock=Lock()
        def during(*_):
            img=np.zeros((1080,1920,4),np.uint8)
            for i in range(28):
                img[378:574,1672:1890,:3]=i
                c.frames._sampler(img,i*.16)
        with patch.object(h,'exploring',side_effect=[False,False,True,True]),patch.object(h.ch,'hud',return_value=True),patch.object(h.ash,'attack',side_effect=during),patch.object(h,'settle') as settle:
            h.combat(c,h.Job(T))
            self.assertEqual([a[0,0,0] for a in settle.call_args.args[2]],list(range(28)))
        self.assertIsNone(c.frames._sampler)
        with patch.object(h,'exploring',return_value=False),patch.object(h.ch,'hud',return_value=True),patch.object(h.ash,'attack',side_effect=Stop('中断')):
            with self.assertRaises(Stop):h.combat(c,h.Job(T))
        self.assertIsNone(c.frames._sampler)
    def test_no_ocr_across_gaps_or_blank_patches(self):
        self.assertEqual(h.material([row()]+[[]]*4+[row()]),{})
        with patch('vision.ocr_engine') as words:
            self.assertFalse(h.read_batch([np.zeros((196,218,3),np.uint8)]*10))
            words.assert_not_called()

    def test_recognizer_names_for_both_rapidocr_versions(self):
        from types import SimpleNamespace
        for name in ['text_recognizer','text_rec']:
            engine=SimpleNamespace(**{name:lambda images:([('甲',.84)]*len(images),0)})
            with patch('vision.ocr_engine',return_value=engine):
                self.assertEqual(h.recognize_lines([None])[0],[('甲',.84)])
        with patch('vision.ocr_engine',return_value=SimpleNamespace()):
            with self.assertRaises(Stop):h.recognize_lines([])
    def test_offline_review_does_not_update_or_start_task(self):
        shots=[np.zeros((196,218,3),np.uint8) for _ in range(26)]
        e=h.archive(T,shots)
        j=h.Job(T)
        j.move('receipt','保存完成',evidence=e)
        drops={h.CLAWS[0]:1}
        with patch.object(h,'read_batch',return_value=drops),patch.object(api,'launch') as launch:
            for p in ({},{'ticket':T,'commit':False},{'ticket':T+'a'},{'ticket':'../'+T[3:]},{'ticket':None}):
                with self.assertRaises(ValueError):api.prepare(None,'HuntProof',p)
            result=api.process(None,'HuntProof',{'ticket':T},Event(),False,print)
            self.assertEqual(result['drops'],drops)
            self.assertTrue(result['linked'] and result['read_only'])
            self.assertEqual(h.Job(T).status(),'待核验')
            launch.assert_not_called()
            c=Mock()
            h.run(c,T)
            self.assertEqual(h.Job(T).status(),'结束')
            self.assertFalse(c.mock_calls)
    def test_corrupt_replay_stays_pending(self):
        shots=[np.full((196,218,3),i,np.uint8) for i in range(29)]
        j=h.Job(T)
        j.move('receipt','已保存',evidence=h.archive(T,shots))
        path=h.evidence_dir(T)
        (path/'009.png').write_bytes((path/'008.png').read_bytes())
        c=Mock()
        with patch.object(h,'read_batch') as read:
            self.assertEqual(h.run(c,T),'已保存')
            self.assertFalse(c.mock_calls)
            (path/'009.png').unlink()
            self.assertEqual(h.review(T),({},0))
            read.assert_not_called()
        self.assertEqual(h.Job(T).status(),'待核验')
    def test_only_one_vote_per_frame_and_no_conflicting_counts(self):
        one=np.full((196,218,3),238,np.uint8)
        two=one.copy()
        two[12,10]=224
        def read(n=1):
            return [('完整的铁血爪牙x'+str(n),.92),('提示',.83),('',0),('',0)],0
        with patch('vision.ocr_engine') as engine:
            fn=engine.return_value.text_recognizer
            fn.return_value=read()
            self.assertFalse(h.read_batch([one,one]))
            self.assertFalse(h.read_batch([one,np.zeros_like(one),two]))
            self.assertEqual(h.read_batch([one,two]),{h.CLAWS[1]:1})
            fn.side_effect=[read(),read(),read(),read(2)]
            self.assertFalse(h.read_batch([one,two]))
    def test_north_scout_rechecks_short_approach(self):
        c=Mock()
        c.direction.return_value=None
        c.ring.return_value=None
        j=h.Job(T)
        j.move('scan','北岸',destination=list(h.NORTH))
        with patch.object(h,'exploring',side_effect=[True,False]):
            self.assertTrue(h.scout(c,j,h.ch.point(3645,281.7)))
        c.walk.assert_called_once()

    def test_eastern_rail_only_on_proven_segment(self):
        f=h.ch.point(3719,319)
        self.assertEqual(h.riverline(f)[0],h.EAST)
        self.assertEqual(h.riverline(f)[-1],h.NORTH)
        self.assertEqual(h.riverline(h.ch.point(*h.NORTH)),())
        d=dict(ticket=T,last=[3723,309],waypoint=list(h.EAST))
        self.assertTrue(h.encounter_near(d,T,h.NORTH))
        self.assertFalse(h.encounter_near(d,'2'*32,h.NORTH))
        self.assertFalse(h.encounter_near(d,T,h.ash.WOLF))
        self.assertFalse(h.encounter_near(dict(d,waypoint=[100,100]),T,h.NORTH))
        self.assertFalse(h.encounter_near(dict(d,last=[3749,334]),T,h.NORTH))
        c=Mock()
        with patch.object(h,'exploring',return_value=False):
            with self.assertRaises(h.ch.Encounter):h.east_probe(c,h.ch.point(3723,309),d)
            c.walk.assert_not_called()
            c.hold.assert_called_once_with(1.6)
    def test_visual_bridge_requires_same_quantity_and_grade(self):
        images=[]
        for i in range(13):
            a=np.zeros((196,218,3),np.uint8)
            a[23:36,10:55]=225
            a[27:37,112:119]=225
            images.append(a)
        frames=[[],[],row('质的铁血爪'),row('质的铁血爪')]+[[]]*6+[row('铁血爪牙'),row('血爪牙劣'),row('爪牙劣')]
        with patch('vision.ocr_engine') as engine:
            reader=engine.return_value.text_recognizer
            reader.return_value=([('劣质的铁血',.84)]+[('',0)]*3,0)
            self.assertEqual(h.material(frames,images),{h.CLAWS[0]:2})
            self.assertEqual(h.material(frames),{})
            reader.return_value=([('完整的铁血',.88)]+[('',0)]*3,0)
            self.assertFalse(h.material(frames,images))
            reader.return_value=([('劣质的铁血',.84)]+[('',0)]*3,0)
            images[6][27:37,112:119]=0
            images[6][27:37,122:129]=225
            self.assertFalse(h.material(frames,images))
        self.assertFalse(h.steady_amount([images[0]]*20,0,0,19))
