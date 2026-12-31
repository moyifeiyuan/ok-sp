"""Fixture-only hook recognition, conflict and landing checks."""
from dataclasses import replace
from unittest.mock import Mock,patch
from hashlib import sha256
import json
import numpy as np
from client import Stop
from test_map_fixture import MapCase
from chest_routes import node
import hook_map as hm


class HookReview(MapCase):
    def setUp(self):
        super().setUp()
        self.f=replace(node(120,100),count=20,error=.3,angle=90)
        self.rows=[('1',3,(143,100,184),(145,102,182))]
        self.first=np.zeros((1080,1920,3),np.uint8)
        self.second=self.first.copy()
        self.second[506,750]=20

    def test_missing_stale_or_changed_overlay(self):
        root=self.tmp
        p=root/hm._FILE
        with patch.object(hm.st,'BASE',root),patch.object(hm.st,'REV','demo'):
            self.assertFalse(hm.index())
            raw=json.dumps(dict(version=1,revision='demo',entries={'1':self.rows[0][1:]})).encode()
            p.write_bytes(raw)
            with patch.object(hm,'_SHA',sha256(raw).hexdigest()):
                self.assertEqual(hm.index(),tuple(self.rows))
                with patch.object(hm.st,'REV','new'):
                    self.assertFalse(hm.index())
                p.write_bytes(raw+b'!')
                self.assertFalse(hm.index())

    def test_ground_preview_is_bound_to_one_target_and_landing(self):
        root=self.tmp
        m=replace(self.at.db['BX0101'],unlock_marker=False)
        row=('77',3,(285,204,190),(287,204,100))
        coverage=[10,11]
        trail=[[287,204,100],[288,204,100]]
        raw=json.dumps(dict(version=1,revision='fixture',hooks=hm._SHA,
                           entries={m.id:{'77':[[m.x,m.y,m.z],row[3],coverage,trail]}})).encode()
        p=root/hm._GROUND
        with patch.object(hm.st,'BASE',root),patch.object(hm.st,'REV','fixture'), \
             patch.object(hm,'_GROUND_SHA',sha256(raw).hexdigest()), \
             patch.object(hm,'index',return_value=[row,('78',3,row[2],row[3])]) as index:
            self.assertFalse(hm.approaches(m))
            p.write_bytes(raw)
            view,=hm.approaches(m)
            self.assertEqual(view['setup'],'77')
            self.assertFalse(view['connected'] or view['verified'] or view['scripted'])
            self.assertFalse(view['ground_preview']['executable'])
            self.assertTrue(view['ground_preview']['simulated'])
            view['ground_preview']['positions'][0][1]=0
            self.assertEqual(hm.approaches(m)[0]['ground_preview']['positions'],trail)
            for bad in (dict(floor='indoor'),dict(y=m.y+1),dict(z=101),dict(uncertain=True),
                        dict(id='BX0102'),dict(unlock_marker=None),dict(unlock_marker=True)):
                self.assertFalse(hm.approaches(replace(m,**bad)))
            with patch.object(hm,'_SHA','other'):
                self.assertFalse(hm.approaches(m))
            index.return_value=[('77',3,row[2],(287,204,101))]
            self.assertFalse(hm.approaches(m))
            index.return_value=[row]
            p.write_bytes(raw+b' ')
            self.assertFalse(hm.approaches(m))

    def test_landmark_is_not_a_route(self):
        with patch.object(hm,'index',return_value=self.rows):
            m=replace(self.at.db['BX0104'],access='upper')
            self.assertFalse(hm.approaches(replace(m,access='')))
            self.assertFalse(hm.approaches(replace(m,z=900)))
            self.assertFalse(hm.approaches(replace(m,floor='sewer')))
            view,=hm.approaches(m)
            self.assertFalse(view['verified'] or view['connected'])
            self.assertNotEqual(view['aim'],view['landing'])
            self.assertFalse(hm.plausible(replace(self.f,angle=-90),960))
            self.assertFalse(hm.plausible(replace(self.f,angle=65),670))

    def test_confirmed_label_is_not_a_landing_or_a_rail(self):
        with patch.object(hm,'index',return_value=self.rows),patch('vision.exploring',return_value=True), \
             patch('prism_task.profile',return_value={}),patch('prism_task.with_key',return_value={}), \
             patch.object(hm,'recognized',return_value=(947,377)) as read:
            def pair(g):
                return hm.observe(self.first,self.second,self.f,g)
            self.assertIsNone(hm.observe(self.first,self.first.copy(),self.f,self.f))
            for g in [replace(self.f,count=4),replace(self.f,angle=93),replace(self.f,x=125)]:
                self.assertIsNone(pair(g))
            read.assert_not_called()
            out=pair(self.f)
            self.assertEqual(out['suggested_setup'],'1')
            self.assertFalse(out['rail_verified'] or out['interacted'] or out['landed'])
            self.rows.append(('2',2,(146,100,720),(145,102,740)))
            conflict=pair(self.f)
            self.assertIsNone(conflict['suggested_setup'])
            self.assertEqual(conflict['count'],2)

    def test_verify_both_labels_and_the_same_target(self):
        with patch('prism_task.hook_at',return_value=(901,100)) as icon, \
                patch('prism_task.hook_text',side_effect=[True,False,True,True]) as ocr, \
                patch('vision.same_spot',return_value=True):
            self.assertIsNone(hm.recognized(self.first,self.second,{}))
            self.assertEqual(hm.recognized(self.first,self.second,{}),(932,169))
            self.assertEqual(ocr.call_count,4)
            icon.side_effect=[(900,100),(904,100)]
            self.assertIsNone(hm.recognized(self.first,self.second,{}))
            self.assertEqual(ocr.call_count,4)

    def test_landing_cannot_be_inferred_from_the_anchor_or_first_sample(self):
        h=node(145,102)
        with patch.object(hm,'index',return_value=self.rows):
            hm.check_landing('1',(145,102),h,h,5)
            self.assertRaises(Stop,hm.check_landing,'1',(143,100),h,h,5)
            self.assertRaises(Stop,hm.check_landing,'1',(145,102),h,node(145,108),5)

    def test_turned_away_keeps_only_the_current_observation_origin(self):
        import gate_route
        m=replace(self.at.db['GT0001'],id='SP3555')
        row=dict(points={'gate':[103,104,220]},instance=8)
        data=[dict(source='street',target=[135,100,270],origin=[120,100,190],interact=False),
              dict(source='portal',target=[135,100,270],origin=[126,103,190],interact=False)]
        c=Mock()
        with patch.object(gate_route,'describe',return_value=row),patch.object(gate_route,'bars_visible',return_value=None), \
                patch('ash_flow.reliable',return_value=self.f),patch('npc_lanes.streets',return_value=[]), \
                patch('special_approach.street_review',return_value=[]),patch('special_approach.rail_views',return_value=data):
            result=gate_route.survey(c,m)
            self.assertFalse(result['bars_matched'] or result['passage_verified'] or result['interacted'])
            self.assertIsNone(result['hook_prompt'])
            view,=result['rail_views']
            self.assertTrue(view['at_origin'])
            self.assertEqual(view['turn_degrees'],0.)
            self.assertFalse(view['interact'])
            c.tap.assert_not_called()
            c.walk.assert_not_called()

    def test_gate_between_target_and_final_fix_prevents_both_interactions(self):
        import atlas_actions as aa
        from atlas_store import mark,progress
        from vision import Word
        m=replace(self.at.db['BX0104'],x=125,y=105)
        pos=replace(self.f,x=125,y=101)
        loc,c=Mock(),Mock()
        loc.fix.return_value=pos
        c.grab.side_effect=[self.first,self.second,self.first]
        door=dict(points=dict(gate=[125,103,30]),yaw=0)
        mark(m.id,'到附近')
        with patch('gate_route.index',return_value={'GT001':door}),patch.object(aa,'exploring',return_value=True), \
                patch.object(aa,'same_spot',return_value=True),patch.object(aa,'words',
                    return_value=[Word('F',975,515),Word('打开宝箱',1094,516)]):
            self.assertRaisesRegex(Stop,'隔门',aa.near_for_hold,m,self.first,loc)
            self.assertRaisesRegex(Stop,'隔门',aa.open_once,c,m,loc)
            self.assertEqual(progress()[m.id],'到附近')
            c.tap.assert_not_called()
            c.button.assert_not_called()

    def test_other_mobility_prompt_blocks_chest(self):
        from atlas_actions import chest_prompt
        from vision import Page,Word
        for competing in ('钩索','升跃装置'):
            words=[Word('F',975,515),Word('打开宝箱',1094,516),Word(competing,905,475)]
            self.assertFalse(chest_prompt(Page(words),self.at.db['BX0104']))

    def test_locate_does_not_claim_another_tasks_fix(self):
        from atlas_store import write_json
        import threading,silver_api as api
        handle=Mock()
        write_json(api.STATE,dict(ticket='this',stage='结束',result='定位'))
        file=self.world/'上次定位.json'
        with patch.object(api,'launch',return_value=('this',handle)),patch.object(api.win32event,'WaitForSingleObject',return_value=0):
            def locate():
                return api.process(self.at,'Locate',{},threading.Event(),False,None)
            write_json(file,dict(ticket='other',x=35,y=50))
            with self.assertRaisesRegex(Stop,'定位结果'):locate()
            write_json(file,dict(ticket='this',x=120,y=100))
            self.assertEqual(locate()['fix']['x'],120)

    def test_two_identical_receipts_do_not_confirm_opening(self):
        import atlas_actions as aa
        from atlas_store import mark,progress
        from vision import Page,Word
        m=self.at.db['BX0104']
        loc,c=Mock(),Mock()
        loc.fix.return_value=replace(self.f,x=m.x,y=m.y)
        c.grab.side_effect=[self.first,self.second,self.first]
        c.read.return_value=(self.second,Page([Word('已获得',971,191),Word('点击空白处关闭',955,933)]))
        mark(m.id,'到附近')
        with patch.object(aa,'exploring',return_value=True),patch.object(aa,'same_spot',return_value=True), \
                patch.object(aa,'words',return_value=[Word('F',975,515),Word('打开宝箱',1094,516)]):
            aa.open_once(c,m,loc)
        self.assertEqual(progress()[m.id],'待核验')
        c.tap.assert_called_once_with('F')
