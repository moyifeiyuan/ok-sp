"""Pure replay of synthetic lamp, stairs and paired lock/chest decisions."""
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np
from client import Stop
from test_map_fixture import MapCase
from vision import Word
import chest_run as ch
import loft_task as lt
import safe_task as st
import safe_reels as sr
import atlas_store as store

class Loft(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id='SP3558',x=2305,y=648)
        self.box=replace(self.at.db['BX0101'],id='SP1874',x=2295,y=649)
        self.at.db.update({p.id:p for p in [self.m,self.box]})
        self.c=Mock()
        self.f=ch.point(2304,648)
        self.enterContext(patch('field_runner.ready',return_value=False))
        self.enterContext(patch('loft_task.ready',return_value=False))
        self.a=np.zeros((1080,1920,3),np.uint8)
    def test_lamp_needs_exact_text_key_and_clear_page(self):
        with patch('loft_task.exploring',return_value=True),patch('loft_task.score',return_value=.96):
            for label,want in [('升跃装置',True),('保险箱',False),('升跃',False)]:
                with patch('loft_task.words',side_effect=[[],[Word(label,1190,455)]]):
                    self.assertEqual(lt.device(self.a,None,1.8),want)
            with patch('loft_task.words',return_value=[Word('确认',0,0)]):
                self.assertFalse(lt.device(self.a,None,2.4))
    def test_full_cursor(self):
        self.a[458:654,813:825,1]=185
        self.a[458:506,601:617,1]=185
        self.assertEqual(sr.cursor(self.a),1)
        self.a[506:555,601:617,1]=185
        self.assertIsNone(sr.cursor(self.a))
        self.a[458:654,601:617,1]=185
        self.assertIsNone(sr.cursor(self.a))
    def test_stairs_bound_and_adjacent_correction(self):
        f=ch.point(2274,646)
        p=ch.point(2276,654)
        self.assertEqual(len(set(lt.adjusted(f,p,n) for n in range(3))),3)
        with patch('chest_run.position',return_value=f):
            with self.assertRaises(Stop):lt.walk(self.c,f,[(2276,654)],Mock())
        self.assertEqual(self.c.walk.call_count,3)
        self.c.tap.assert_not_called()
    def test_before_after(self):
        # The icon scores are supplied by the fixture. No private game template is read.
        source=self.enterContext(patch('numpy.load'))
        source.return_value.__enter__.return_value={'key':object(),'label':object()}
        for opened in [False,True]:
            labels=[Word('开启宝箱',207,117),Word('查看',187,192)] if opened else [
                Word('开启宝箱',207,79),Word('保险箱',198,154),Word('查看',187,229)]
            c=self.a[410:742,895:1470]
            c.fill(0)
            i=0 if opened else 1
            y=labels[i].y
            c[y-29:y-27,112:316]=(100,190,211)
            c[y+27:y+29,112:316]=(100,190,211)
            def score(region,ref):
                if region.shape[1]>100:return .95
                return .95 if region[24,20,1] else .1
            c[y,39,1]=231
            with patch('safe_task.words',return_value=labels),patch('vision.score',side_effect=score):
                self.assertEqual(st.paired(c,1.6,opened=opened)[0],labels[i].s)
                self.assertIsNone(st.paired(c,1.6,opened=not opened))
                c[labels[1-i].y,39,1]=231
                self.assertIsNone(st.paired(c,1.6,opened=opened))
                c[labels[1-i].y,39,1]=0
                c[y+27:y+29]=0
                self.assertIsNone(st.paired(c,1.6,opened=opened))
    def test_no_retrigger_lift(self):
        for phase in ('升跃待核验','翻窗待核验'):
            store.write_json(lt.path(),dict(phase=phase))
            with patch('safe_task.validate'),self.assertRaises(Stop):lt.enter(self.c,self.m,self.f,'t')
        self.c.tap.assert_not_called()
    def test_companion_counts_towards_cap(self):
        d=dict(opened=[self.m.id],ticket='t',safes=True,goal=2,ids=[],loft_job='t',skipped={})
        store.mark(self.m.id,'已确认')
        def record(c,m,f,d):d['opened'].append(m.id)
        with patch('chest_run.position',return_value=self.f),patch('chest_run.prompt',return_value=True),patch('chest_run.verify_chest',side_effect=record),patch('loft_task.leave') as leave:
            ch.resume_position(self.c,self.at,d)
            self.assertEqual(d['opened'],['SP3558','SP1874'])
            leave.assert_not_called()
    def test_explicit_ids_do_not_add_companion(self):
        d=dict(opened=[self.m.id],ticket='t',safes=True,goal=2,ids=[self.m.id,'BX0101'],loft_job='t',skipped={})
        with patch('chest_run.position',return_value=self.f),patch('chest_run.verify_chest') as go,patch('loft_task.leave',return_value=ch.point(2265,665)) as leave:
            ch.resume_position(self.c,self.at,d)
            leave.assert_called_once()
            go.assert_not_called()
            self.assertNotIn('loft_job',d)
