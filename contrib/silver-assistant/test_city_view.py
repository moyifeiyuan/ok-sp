"""Street observation with interrupted short pulses, no desktop inputs."""
import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import test_city_chest as fixture
import city_chest as cc
import city_travel as ct
import city_view as view
import collection as co
import chest_run as ch
import atlas_store as st
from client import Stop
from vision import Word

FOUND=('基础宝箱',(1020,540))


class TestObservation(fixture.MapCase):
    run_box=fixture.TestCityChest.run_box

    def setUp(self):
        super().setUp()
        template=self.tmp/'synthetic'
        template.mkdir()
        np.savez(template/'chest_key.npz',key=np.arange(300,dtype=np.uint8).reshape(10,10,3))
        self.enterContext(patch('city_view.ROOT',template))
        # Use the same synthetic map and client without inheriting the street
        # suite. Create the target directly at a recorded arrival.
        m=self.m=replace(self.at.db['BX0101'],x=1200.,y=205.,unlock_marker=False)
        self.at.db={m.id:m}
        h=np.zeros((81,81),np.int16)
        goal=np.zeros_like(h,bool)
        x,y=np.indices(h.shape)
        goal[:]=(np.hypot(x-40,y-40)<=6.1)&(np.hypot(x-40,y-40)>=3.6)
        h[np.hypot(x-40,y-40)<3.5]=-32768
        self.chart=cc.Approach(m.id,[m.x,m.y,m.z],h,goal,h,h)
        self.enterContext(patch.object(cc,'bank',return_value={m.id:self.chart}))
        self.f=fixture.Fix(1196.8,205.,90.,1.36,22,.23)
        self.data=cc.context(m.id)
        pos=[self.f.x,self.f.y]
        ct.save(m,dict(phase='arrival',origin=pos,last=pos,steps=4,seconds=0.,cursor=6.,speed=16.,
             stalls=0,detours=0,walls=[],recent=[],height=None,signature=ct.signature(m,self.data)))
        st.write_json(self.world/'上次定位.json',dict(x=self.f.x,y=self.f.y))
        st.write_json(ch.STATE,dict(ticket='original',phase='核对交互',all_mode=True,safes=False,
            target=m.id,street_leg=dict(target=m.id,source=None,digest=cc.DIGEST),
            goal=1,opened=[],ids=[],skipped={},uncertain=[]))
        self.c=fixture.Mock(cancel=fixture.threading.Event())
        self.c.grab.return_value=np.zeros((1080,1920,3),np.uint8)
        self.c.walk.side_effect=self.walk
        self.prompt=self.enterContext(patch.object(ch,'prompt',return_value=None))
        self.enterContext(patch.object(ch,'position',side_effect=lambda *a,**k:self.f))
        for k,v in [('city_routes.panels',[]),('city_view.active',True),('prism_task.profile',{}),
                    ('prism_task.visible',False),('chest_run.exploring',True),('chest_run.icon_rows',{}),
                    ('chest_run.words',[]),('chest_run.same_spot',True),('chest_run.read_prompt',None),
                    ('chest_run.toast',dict(晶体=5,盎司=100)),('oksp_receipt.cross_check',dict(conflict=False)),
                    ('chest_run.capture_receipt',[np.full((1080,1920,3),n,np.uint8) for n in range(2)]),
                    ('gate_route.near_panel',False)]:
            self.enterContext(patch(k,return_value=v))

    def read(self):return ct.read(self.m,self.data)

    def walk(self,key,seconds):
        rec=self.read()
        self.assertEqual(rec['view_seconds'],seconds)
        self.assertEqual(len(rec['views']),self.c.walk.call_count)
        self.assertFalse(co.load('宝箱巡查').get('pending'))
        dx,dy=fixture.lane.direction(self.f.angle+45*ct.scout.KEYS.index(key))
        self.assertAlmostEqual(dx,rec['view_vector'][0])
        self.assertAlmostEqual(dy,rec['view_vector'][1])
        self.f=replace(self.f,x=self.f.x+dx*16*seconds,y=self.f.y+dy*16*seconds)

    def test_stationary_edge_requires_prompt_and_never_walks(self):
        self.f=replace(self.f,x=1194.9)
        self.assertFalse(self.chart.near(self.f))
        self.assertTrue(self.chart.prompt_site(self.f))
        rec=self.read()
        rec.update(last=[self.f.x,self.f.y],stationary=True)
        ct.save(self.m,rec)
        self.prompt.side_effect=[FOUND,FOUND]
        self.run_box()
        self.c.walk.assert_not_called()
        self.c.tap.assert_called_once_with('F')

    def test_stationary_edge_does_not_expand_movement_mask(self):
        self.f=replace(self.f,x=1194.9)
        self.assertFalse(self.chart.near(self.f))
        self.assertTrue(self.chart.prompt_site(self.f))
        self.chart.plane='estimated'
        self.assertFalse(self.chart.prompt_site(self.f))
        self.chart.plane=None
        rec=self.read()
        rec.update(last=[self.f.x,self.f.y],stationary=True)
        ct.save(self.m,rec)
        with self.assertRaises(Stop):self.run_box()
        self.c.tap.assert_not_called()
        self.c.walk.assert_not_called()

    def test_delayed_confirmation_never_walks(self):
        self.prompt.side_effect=[None,FOUND,FOUND,FOUND]
        self.run_box()
        self.c.walk.assert_not_called()
        self.c.tap.assert_called_once_with('F')

    def test_change_side_once(self):
        self.prompt.side_effect=lambda *a,**k:FOUND if self.c.walk.call_count else None
        self.run_box()
        self.c.walk.assert_called_once()
        self.c.tap.assert_called_once_with('F')
        self.assertNotIn('view_vector',self.read())
        self.assertTrue(co.verified_batch(co.load('宝箱巡查'),1))

    def test_interrupted_after_walk_does_not_send_again(self):
        def stop(*args):
            self.walk(*args)
            raise Stop('F9')
        self.c.walk.side_effect=stop
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.assertIn('view_vector',self.read())
        self.prompt.return_value=FOUND
        self.run_box('next-ticket')
        self.assertNotIn('view_vector',self.read())
        self.c.walk.assert_called_once()
        self.c.tap.assert_called_once_with('F')

    def test_no_displacement_not_retried(self):
        self.c.walk.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box,'next-ticket')
        self.assertTrue(self.read()['view_stalled'])
        self.c.walk.assert_called_once()
        self.c.tap.assert_not_called()

    def test_budget_persists(self):
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box)
        self.assertEqual(self.c.walk.call_count,view.LIMIT)
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box,'next-ticket')
        self.assertEqual(self.c.walk.call_count,view.LIMIT)
        self.c.tap.assert_not_called()

    def test_conflicting_second_read(self):
        self.prompt.side_effect=[FOUND,None]
        self.assertRaisesRegex(Stop,'免费开箱',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_other_interaction(self):
        with patch.object(ch,'words',return_value=[Word('交谈',200,100)]):
            self.assertRaisesRegex(Stop,'存在其他交互',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_price_pending(self):
        with patch.object(ch,'words',return_value=[Word('确认支付',200,100)]):
            self.assertRaisesRegex(Stop,'消费',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_unreadable_f_glyph(self):
        with patch.object(ch,'score',return_value=.92):
            self.assertRaisesRegex(Stop,'交互键',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_runner_disappears(self):
        with patch.object(view,'active',return_value=False):
            self.assertRaisesRegex(Stop,'跑图角色',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_jump_after_interruption(self):
        self.c.walk.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.f=replace(self.f,x=self.f.x+7)
        self.assertRaises(Stop,self.run_box,'changed-position')
        self.c.walk.assert_called_once()
        self.c.tap.assert_not_called()

    def test_no_reissue_after_f(self):
        self.prompt.side_effect=lambda *a,**k:FOUND if self.c.walk.call_count else None
        self.c.tap.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.run_box)
        self.assertRaises(Stop,self.run_box,'new-ticket')
        self.c.tap.assert_called_once_with('F')
        self.c.walk.assert_called_once()

    def test_record_shape(self):
        d=self.read()
        for values in [dict(views='bad'),dict(views=[d['last']]*4),dict(view_vector=[0,1]),dict(view_stalled=1),
                       dict(view_seconds=.04),dict(views=[d['last']],view_vector=[0,0],view_seconds=.04)]:
            self.assertRaises(Stop,view.state,dict(d,**values))

    def test_obstacle(self):
        self.assertIsNone(view.choose(self.chart,self.f,[dict(x=1197,y=205,radius=4)],[],15))

    def test_last_moment_glyph(self):
        with patch.object(ch,'score',side_effect=[.08,.08,.91]):
            self.assertRaisesRegex(Stop,'交互键',self.run_box)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_stale_reservation_not_overwritten(self):
        def change(key,seconds):
            self.walk(key,seconds)
            stale=self.read()
            stale['ticket']='different-run'
            ct.save(self.m,stale)
        self.c.walk.side_effect=change
        self.assertRaisesRegex(Stop,'断点变化',self.run_box)
        self.assertEqual(self.read()['ticket'],'different-run')
        self.assertIn('view_vector',self.read())
        self.c.tap.assert_not_called()
