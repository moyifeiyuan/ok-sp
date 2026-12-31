from dataclasses import replace
from copy import deepcopy
from unittest.mock import Mock, patch
from atlas_cv import Fix
from client import Stop
from test_map_fixture import MapCase
import city_hook as h
import street_yaw as yaw


class TestCityHook(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['BX0101'],id=h.TARGET)
        self.at.db[h.TARGET]=self.m
        self.d=dict(target=h.TARGET,all_mode=True,ids=[],safes=False,hooks=True,
                    phase='寻路',goal=1,opened=[],ticket='b'*32,
                    hook_road=dict(target=h.TARGET,marker=h.marker()))
        self.f=Fix(*h.ce.GATES[h.GATE][-1],30,1.37,24,.18)
        self.c=Mock()

    def test_last_slot_only(self):
        d=dict(goal=2,opened=[])
        with patch('city_hook.offer',return_value={'id':h.TARGET}) as offer:
            self.assertIsNone(h.select(self.at,self.f,d))
            d.update(goal=1,street_leg={'active':True})
            self.assertIsNone(h.select(self.at,self.f,d))
            offer.assert_not_called()
            d.pop('street_leg')
            self.assertEqual(h.select(self.at,self.f,d),self.m)
            self.assertEqual(d['hook_road'],self.d['hook_road'])

    def test_resume_must_match(self):
        h.validate(self.d,True,True)
        for args in ((False,True),(True,False)):
            with self.assertRaises(Stop):h.validate(self.d,*args)
        for edit in (dict(goal=2),dict(grid_leg={'active':1}),dict(pending=h.TARGET),
                     dict(target='SP0001'),dict(hook_leg=1),dict(hook_leg={}),
                     dict(hook_road=dict(self.d['hook_road'],marker='old')),
                     dict(hook_road=dict(self.d['hook_road'],street_leg='invalid'))):
            with self.assertRaises(Stop):h.validate(dict(self.d,**edit),True,True)

    def test_issued_never_repeats(self):
        self.d['hook_road']['street_leg']=dict(phase='arrival')
        self.d['hook_leg']=dict(target=h.TARGET,setup=h.KEY,stage='issued',source=self.d['ticket'])
        with self.assertRaisesRegex(Stop,'不重复挂钩'):h.follow(self.c,self.at,self.m,self.d)
        self.assertFalse(self.c.mock_calls)

    def test_gate_specific_yaw(self):
        f=replace(self.f,x=yaw.CENTER[0],y=yaw.CENTER[1])
        d=dict(last=list(yaw.CENTER[:2]),seconds=0,phase='walk',yaw=yaw.begin(f,yaw.CENTER[2],h.GATE))
        yaw.validate(d,h.GATE)
        with self.assertRaises(Stop):yaw.validate(d)
        d['yaw'].pop('gate')
        yaw.validate(d)
        with self.assertRaises(Stop):yaw.validate(d,h.GATE)

    def test_roof_gate_needs_finer_alignment(self):
        f=replace(self.f,x=yaw.CENTER[0],y=yaw.CENTER[1],angle=23.504)
        turn=yaw.begin(f,yaw.CENTER[2],h.GATE)
        self.assertTrue(yaw.plan(turn,f))
        turn.update(phase='ready')
        with self.assertRaises(Stop):yaw.validate(dict(yaw=turn),h.GATE)
        turn.update(angle=30.392)
        yaw.validate(dict(yaw=turn),h.GATE)

    def arrival(self):
        self.d['hook_road']['street_leg']=dict(phase='arrival',last=[self.f.x,self.f.y],steps=321)
        self.saved=deepcopy(self.d)
        mock=self.enterContext
        mock(patch('city_hook.bind',return_value=(self.m,({'aim':[1,2,3]},{}))))
        mock(patch('chest_hook.guard'))
        mock(patch('collection.load',return_value=self.saved))
        mock(patch('hook_map.index',return_value=[]))
        mock(patch('hook_scout.corridor',return_value=True))
        mock(patch('city_entry.Journey.run',return_value=self.f))
        return mock(patch('chest_hook.transfer',return_value=None))

    def test_missing_prompt_preserves_arrival(self):
        transfer=self.arrival()
        with self.assertRaisesRegex(Stop,'未按 F'):h.follow(self.c,self.at,self.m,self.d)
        transfer.assert_called_once()
        self.assertEqual(self.saved,self.d)
        self.c.tap.assert_not_called()

    def test_guard_rejects_changed_checkpoint(self):
        transfer=self.arrival()
        self.saved['hook_road']['street_leg']['steps']+=1
        with self.assertRaisesRegex(Stop,'状态已变更'):h.follow(self.c,self.at,self.m,self.d)
        transfer.assert_not_called()

    def test_other_heading_cannot_trigger_hook(self):
        transfer=self.arrival()
        with patch('city_entry.Journey.run',return_value=replace(self.f,angle=yaw.TARGET)):
            with self.assertRaisesRegex(Stop,'朝向不符'):h.follow(self.c,self.at,self.m,self.d)
        transfer.assert_not_called()

    def interrupted(self):
        from hook_step import KEYS
        self.f=replace(self.f,angle=0)
        self.s=Mock()
        self.s.safe.return_value=True
        self.s.segment.return_value=True
        self.s.step.return_value=(KEYS[0],.16,4.5)
        self.s.distance.side_effect=lambda f:20-(f.x-self.f.x)
        self.cache=Mock()
        self.cache.matches.return_value=True
        row=dict(target=h.TARGET,source=self.d['ticket'],setup=h.KEY)
        self.d.pop('hook_road')
        self.d.update(hook_street_result=row,hook_leg=dict(row,stage='walk',steps=0,stalled=[],
                      at=[self.f.x,self.f.y],angle=0,roof_move=dict(steps=0,marker=h.marker(),
                      plan=list(self.s.step.return_value))))
        self.stage=self.enterContext(patch('chest_hook.stage'))
        self.enterContext(patch('chest_routes.failed',return_value=[]))

    def recover(self,dx):
        end=replace(self.f,x=self.f.x+dx)
        h.hook.resume_roof_step(self.c,self.m,self.d,self.s,self.cache,{},'a','b',end,end)

    def test_interrupted_step_charged_once(self):
        self.interrupted()
        self.recover(3)
        self.stage.assert_called_once()
        self.assertNotIn('roof_move',self.d['hook_leg'])
        self.assertEqual(self.d['hook_leg']['steps'],1)
        self.assertEqual(self.d['steps'],1)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_wrong_direction_and_excessive_travel(self):
        self.interrupted()
        for dx in (-2,6):
            with self.assertRaises(Stop):self.recover(dx)
        self.s.segment.return_value=False
        with self.assertRaises(Stop):self.recover(3)
        self.stage.assert_not_called()
        self.assertEqual(self.d['hook_leg']['steps'],0)

    def test_landmark_and_plan_must_match(self):
        self.interrupted()
        self.cache.matches.side_effect=[True,False]
        with self.assertRaises(Stop):self.recover(2)
        self.d['hook_leg']['roof_move']['plan'][2]=8
        with self.assertRaises(Stop):self.recover(2)
        self.stage.assert_not_called()
        self.assertIn('roof_move',self.d['hook_leg'])
