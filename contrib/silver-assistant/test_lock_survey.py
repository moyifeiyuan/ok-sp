import json,threading
from unittest.mock import Mock,patch
from dataclasses import replace
import atlas_job,atlas_store as store,chest_run as ch,indoor_lock as il,safe_task as st,silver_api as api
from client import Stop
from test_map_fixture import MapCase

class LockSurvey(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id='SP1')
        self.at.db[self.m.id]=self.m
        self.f=ch.point(self.m.x,self.m.y-3)
        self.c=Mock()
        for module,name,value in ((st,'exploring',True),(st,'prompt',True),(ch,'position',self.f),
                                  (ch,'travel',self.f),(st,'validate',None)):
            self.enterContext(patch.object(module,name,return_value=value))

    def survey(self,meters,seen=True):
        with patch.object(il,'range_of',side_effect=meters),patch.object(ch,'opening',return_value=seen) as read:
            ch.approach_puzzle(self.c,self.at,self.m,'trip')
            self.c.tap.assert_not_called()
            self.c.button.assert_not_called()
            self.c.press_ui.assert_not_called()
            record=json.loads((self.world/'机关寻路.json').read_text('utf8'))
            self.assertFalse(record['lockbox']['interacted'] or record['lockbox']['solved'])
            self.assertEqual(record['lockbox']['status'],record['phase'])
            self.assertEqual(record['lockbox']['prompt_verified'],record['phase']=='到附近')
            return record,read

    def test_cannot_claim_arrival_from_flat_position(self):
        for values,seen,status in [([2,None,2],True,'到附近'),([2,2,6],True,'距离未核实'),
                ([6,6,6],True,'复核楼层'),([2,2,2],False,'交互未核实'),
                ([None,None,3],True,'距离未核实'),([2,4,2],True,'距离未核实')]:
            with self.subTest(values=values,seen=seen):
                d,read=self.survey(values,seen)
                self.assertEqual(d['phase'],status)
                if status in ('距离未核实','复核楼层'):read.assert_not_called()
                ok=status=='到附近'
                self.assertEqual(store.progress()[self.m.id],'到附近' if ok else '受阻')
                self.assertEqual(atlas_job.outcome('puzzle',self.m.id,'trip'),'结束' if ok else '目标未达')

    def test_refine_requires_fresh_read_and_stable_position(self):
        with patch.object(st,'prompt',return_value=None),patch.object(st,'refine',return_value=self.f) as closer:
            d,_=self.survey([4,4,4,2,2,None])
            self.assertEqual(d['lockbox']['meters'],2)
            closer.assert_called_once_with(self.c,self.m,self.f)
        with patch.object(ch,'position',side_effect=[self.f,ch.point(self.m.x+5,self.m.y)]):
            with self.assertRaisesRegex(Stop,'位置变化'):self.survey([3,3,3])

    def test_no_overwrite_across_targets_but_read_only_survey_allowed(self):
        path=self.world/'锁箱任务.json'
        for phase in ('准备交互','转盘','待核验'):
            store.write_json(path,dict(ticket='first',phase=phase,target='SP2'))
            old=path.read_bytes()
            with self.assertRaisesRegex(Stop,'待核验'):st.run(self.c,self.at,self.m,'second')
            with self.assertRaisesRegex(ValueError,'待核验'):api.prepare(self.at,'Safe',dict(id='SP1',commit=True))
            preview=api.process(self.at,'Safe',dict(id='SP1'),threading.Event(),False,None)
            self.assertFalse(preview['can_start'])
            self.assertIn('SP2',preview['blocked_reason'])
            self.survey([2,2,2])
            self.assertEqual(old,path.read_bytes())
        store.mark('SP2','已确认')
        self.assertFalse(st.pending_reason())
        path.write_bytes(b'{')
        with self.assertRaisesRegex(Stop,'无法读取'):st.run(self.c,self.at,self.m,'skip')
        self.assertEqual(path.read_bytes(),b'{')
