"""Replay a garden-to-street detour on a fixture, including a worker restart."""
from dataclasses import replace
from unittest.mock import Mock,patch

import numpy as np

from client import Stop
import atlas_store as st
import chest_run as ch
import collection
import material_route as batch
import material_transit as road
import material_trip as trip
import oksp_chest as ui
from test_map_fixture import MapCase


class TransitTests(MapCase):
    def setUp(self):
        super().setUp()
        obj=self.at.db['BX0101']
        self.at.db['SP2439']=replace(obj,id='SP2439',x=4560,y=559)
        self.m=replace(obj,id='MT1',item='material',x=4883,y=829,name='金枝槲寄生')
        self.at._materials={'MT1':self.m,'MT2':replace(self.m,id='MT2',x=4893)}
        self.f=ch.point(4555,458)
        self.d=dict(mode='material',phase='寻路',target='MT1',ticket='first',steps=28,
                    start=[4614,602],last=[4547,457],transit=True,street_reached=True)
        self.batch=dict(name=self.m.name,phase='走访中',rows=[],visited={},ticket='first',
                        count=2,active='MT1')
        ch.checkpoint(self.d)
        st.write_json(self.world/'材料批次.json',self.batch)
        st.write_json(self.world/'上次定位.json',dict(x=self.f.x,y=self.f.y))

    def test_enter_park_through_gap_and_reject_blocked_gate(self):
        f=ch.point(4910,769)
        self.assertFalse(road.park(self.at,f,self.m))
        self.at.db['SP2446']=replace(self.m,id='SP2446',x=5017,y=841)
        walls=[dict(x=x,y=y) for x,y in [(4956,772),(4928,793),(4896,773)]]
        with patch.object(ch.paths,'failed',return_value=walls):
            line=road.park(self.at,f,self.m)
            self.assertIn(ch.point(4970,772),line)
            self.assertIn(ch.point(4965,787),line)
            self.assertFalse(ch.paths.obstructed(f,line,walls))
            walls.append(dict(x=4965,y=787))
            self.assertFalse(road.park(self.at,f,self.m))

    def test_corridor_only_for_the_right_neighborhood(self):
        origin=ch.point(4614,603)
        path=road.path(self.at,origin,self.m)
        self.assertEqual([ch.paths.xy(p) for p in path],list(road.PATH))
        self.assertFalse(road.path(self.at,origin,replace(self.m,y=1200)))
        self.assertFalse(road.path(self.at,origin,replace(self.m,uncertain=True)))
        self.assertFalse(road.path(self.at,ch.point(4415,708),self.m))
        self.at.db.pop('SP2439')
        self.assertFalse(road.path(self.at,origin,self.m))

    def test_downstairs_projection_ignored_but_not_encounters(self):
        origin=ch.point(4614,603)
        b=dict(x=4577,y=523,id='MT1103011',radius=11)
        with patch.object(ch.paths,'failed',return_value=[b]):
            self.assertTrue(road.path(self.at,origin,self.m))
            b.update(kind='fight')
            self.assertFalse(road.path(self.at,origin,self.m))
            b.update(kind='wall',id='MT1')
            self.assertFalse(road.path(self.at,origin,self.m))

    def test_resume_preview_keeps_original_target_outside_initial_radius(self):
        self.assertGreater(self.f.distance(self.m),420)
        self.assertEqual(batch.preview(self.at,self.m.name,2)['choices'],['MT1','MT2'])
        line=road.path(self.at,self.f,self.m)
        self.assertEqual(ch.paths.xy(line[0]),road.STREET[0])
        self.assertEqual(ch.paths.xy(line[-1]),road.STREET[-1])
        self.assertEqual(ch.material_limit(self.d),96)
        self.assertEqual(ch.material_limit(dict(self.d,street_reached=False)),64)
        self.assertEqual(ch.material_limit(dict(self.d,transit=False)),64)

    def test_no_new_distant_route_or_teleport(self):
        for edit in [dict(ticket='new'),dict(phase='受阻'),dict(target='MT2'),
                     dict(transit=False),dict(start=[4555,458]),dict(last=[4555,523]),
                     dict(last=None),dict(start=[0,float('nan')])]:
            self.assertFalse(road.resumable(self.at,self.f,self.m,dict(self.d,**edit),'first'))
        with patch.object(ch,'position',return_value=self.f):
            c=Mock()
            with self.assertRaisesRegex(Stop,'420'):trip.run(c,self.at,'MT1','new')
            c.walk.assert_not_called()

    def test_resume_after_interruption_between_ticket_and_first_frame(self):
        with patch.object(ch,'position',return_value=self.f),patch.object(trip,'run',side_effect=Stop('停在首帧')):
            with self.assertRaisesRegex(Stop,'首帧'):batch.run(Mock(),self.at,self.m.name,2,'second')
        state=collection.load(batch.FILE)
        self.assertEqual(batch.pending_ticket(state,self.d),'first')
        self.assertEqual(batch.preview(self.at,self.m.name,2)['choices'][0],'MT1')
        c=Mock()
        c.grab.return_value=np.zeros((1080,1920,3),np.uint8)
        with patch.object(ch,'position',return_value=self.f),patch.object(ch,'follow',side_effect=Stop('检查断点')), \
                patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)),patch.object(trip,'exploring',return_value=True):
            with self.assertRaisesRegex(Stop,'检查断点'):batch.run(c,self.at,self.m.name,2,'third')
        latest=trip.saved()
        self.assertEqual(latest['start'],self.d['start'])
        self.assertEqual(latest['ticket'],'third')
        self.assertTrue(latest['street_reached'])
        self.assertEqual(latest['steps'],28)

    def test_lost_link_keeps_checkpoint_without_sending_input(self):
        bad=ch.point(4501,498)
        with patch.object(ch,'position',return_value=bad),patch.object(trip,'run') as run:
            self.assertRaisesRegex(Stop,'保留批次',batch.run,Mock(),self.at,self.m.name,2,'second')
            run.assert_not_called()
        self.assertEqual(collection.load(batch.FILE),self.batch)

    def test_only_confirmed_same_ticket_street_fight_and_one_attempt(self):
        last=dict(self.d,last=[4720,459])
        c=Mock()
        c.grab.side_effect=[np.zeros((2,2)),np.ones((2,2))]
        save=Mock()
        with patch.object(batch,'street_encounter',return_value=True),patch.object(ch,'combat') as fight:
            with self.assertRaises(Stop):batch.defend_street(c,self.batch,save)
            ch.checkpoint(dict(last,ticket='other'))
            with self.assertRaises(Stop):batch.defend_street(c,self.batch,save)
            ch.checkpoint(last)
            batch.defend_street(c,self.batch,save)
            self.assertEqual(self.batch['defense']['phase'],'已返回探索')
            with self.assertRaises(Stop):batch.defend_street(c,self.batch,save)
            fight.assert_called_once_with(c,strict=True)
            self.assertEqual(save.call_count,2)

    def test_duplicate_or_changed_battle_frames_do_not_start_action(self):
        ch.checkpoint(dict(self.d,last=[4720,459]))
        c=Mock()
        a=np.zeros((2,2))
        with patch.object(batch,'street_encounter',side_effect=[True,False]),patch.object(ch,'combat') as fight:
            c.grab.side_effect=[a,a.copy(),a,np.ones_like(a)]
            for _ in range(2):
                self.assertRaises(Stop,batch.defend_street,c,self.batch,Mock())
            fight.assert_not_called()
        self.assertNotIn('defense',self.batch)

    def test_default_encounter_stays_walk_only(self):
        with patch.object(ch,'position',side_effect=ch.Encounter('遇敌')),patch.object(batch,'defend_street') as defend:
            with self.assertRaises(ch.Encounter):batch.run(Mock(),self.at,self.m.name,2,'first')
            defend.assert_not_called()

    def test_street_prompt_and_hud_required(self):
        frame=Mock()
        def label(s,conf=.97):return Mock(s=s,score=conf)
        with patch.object(ch,'hud',return_value=True) as hud,patch('vision.words') as text:
            text.return_value=[label('击败所有敌人：'),label('1/3')]
            self.assertTrue(batch.street_encounter(frame))
            hud.return_value=False
            self.assertFalse(batch.street_encounter(frame))
            hud.return_value=True
            for word in [label('击败所有敌人：3/3'),label('领取奖励'),label('击败所有敌人：0/3',.3),
                         label('击败所有敌人：0/4'),label('0/3')]:
                text.return_value=[word]
                self.assertFalse(batch.street_encounter(frame))

    def test_defense_is_opt_in_and_preview_sends_nothing(self):
        import threading
        import silver_api
        p=dict(material=self.m.name,count=2)
        with patch.object(silver_api,'launch') as go:
            def request(p):
                return silver_api.process(self.at,'GatherRoute',p,threading.Event(),False,lambda _:None)
            self.assertFalse(request(p)['defend'])
            self.assertTrue(request(dict(p,defend=True))['defend'])
            with self.assertRaises(ValueError):request(dict(p,defend=1))
            with self.assertRaises(PermissionError):request(dict(p,defend=True,commit=True))
            go.assert_not_called()

    def test_real_obstacles_expire_before_verified_arrivals(self):
        with patch('material_route.time.time',return_value=1000):
            batch.record_stop(self.batch,dict(target='MT1',phase='受阻'))
            batch.record_stop(self.batch,dict(target='MT2',phase='已靠近'))
            self.assertEqual(set(batch.cooling(self.batch)),{'MT2'})
            self.assertEqual(set(batch.recent_blocks(self.batch)),{'MT1'})
        with patch('material_route.time.time',return_value=1301):
            self.assertEqual(set(batch.cooling(self.batch)),{'MT2'})
            self.assertEqual(batch.recent_blocks(self.batch),{})

    def test_legacy_cooldown_moves_only_a_documented_failed_stop(self):
        last=dict(self.batch,phase='批次结束',rows=[dict(target='MT1',phase='受阻')],
                  visited={'MT1':980,'MT2':990})
        st.write_json(self.world/'材料批次.json',last)
        with patch('material_route.time.time',return_value=1020):
            new=batch.current(self.m.name,2)
            self.assertEqual(set(new['visited']),{'MT2'})
            self.assertEqual(set(batch.recent_blocks(new)),{'MT1'})

    def test_arcade_exit_backtracks_and_never_cuts_across_the_overpass(self):
        line=road.path(self.at,ch.point(4979,478),self.m)
        self.assertEqual(ch.paths.xy(line[0]),(4950,478))
        self.assertLess(line[1].y,450)
        self.assertTrue(all(y<485 for x,y in road.STREET if 4670<x<4800))
        with patch.object(ch.paths,'failed',return_value=[dict(x=4950,y=478,kind='fight')]):
            self.assertFalse(road.path(self.at,ch.point(4979,478),self.m))

    def test_park_exit_joins_street_and_replans_only_through_gap(self):
        m=replace(self.at.db['BX0101'],id='SP2588',x=5037,y=704)
        start=ch.point(4897,875)
        blocks=[dict(x=4956,y=772,radius=11)]
        full=ch.itinerary(start,m,blocks)
        self.assertEqual([ch.paths.xy(p) for p in full[:6]],list(reversed(ch.paths.PARK_GATE)))
        self.assertEqual(full[-1],m)
        for f in full[:5]:
            line=ch.planned(f,m,blocks)
            self.assertIn(ch.point(4974,748),line)
            self.assertNotIn(f,line)
            self.assertFalse(ch.paths.obstructed(f,line,blocks))
        for kind in ('wall','fight'):
            closed=blocks+[dict(x=4965,y=787,radius=11,kind=kind)]
            self.assertFalse(ch.itinerary(start,m,closed))
            self.assertFalse(ch.planned(start,m,closed))
        self.assertFalse(ch.paths.park_exit(start,replace(m,uncertain=True),[]))
        self.assertFalse(ch.paths.park_exit(ch.point(4891,769),m,[]))
        self.assertFalse(ch.paths.park_exit(start,replace(m,y=875),[]))

    def test_tram_exit_avoids_the_northern_planter(self):
        f=ch.point(4950.64,709.25)
        m=replace(self.at.db['BX0101'],id='SP2588',x=5037,y=704)
        blocks=[dict(x=5012,y=724),dict(x=4996,y=756)]
        line=ch.itinerary(f,m,blocks)
        self.assertIn(ch.point(4985,741),line)
        self.assertEqual(line[-1],m)
        self.assertFalse(ch.paths.obstructed(f,line,blocks))
        blocks.append(dict(x=5006,y=741,kind='fight',radius=25))
        self.assertFalse(ch.itinerary(f,m,blocks))
        self.assertFalse(ch.planned(f,m,blocks))

    def test_resumed_auto_walk_preserves_budget_and_requires_two_fixes(self):
        from atlas_walk import navigate
        m=self.at.db['BX0101']
        end=ch.point(m.x,m.y)
        f=ch.point(m.x-34,m.y)
        c=Mock()
        d=dict(mode='walk',target=m.id,steps=25,reroutes=1,last=[f.x-4,f.y],start=[f.x-120,f.y])
        with patch.object(ch,'position',return_value=f),patch.object(ch,'travel',return_value=end) as go, \
                patch('atlas_walk.inspect_stop',return_value=end):
            d['observation']=None
            navigate(c,self.at,m,d)
            go.assert_called_once_with(c,m,f,d)
        self.assertEqual(d['steps'],25)
        self.assertEqual(st.progress()[m.id],'到附近')
        c.tap.assert_not_called()
        self.assertFalse(ch.STATE.exists())
        with patch.object(ch,'position',return_value=ch.point(f.x-100,f.y)),patch.object(ch,'travel') as go:
            self.assertRaisesRegex(Stop,'断点',navigate,c,self.at,m,d)
            go.assert_not_called()
        st.mark(m.id,'待核验')
        c.reset_mock()
        self.assertRaises(Stop,navigate,c,self.at,m,d)
        c.begin.assert_not_called()

    def test_crossing_budget_requires_ordered_landmarks(self):
        d=dict(self.d)
        for p in [road.MILESTONES[1],(4724,484)]:
            road.credit(d,ch.point(*p),ch.point(*p))
        self.assertEqual(ch.material_limit(d),96)
        for i,xy in enumerate(road.MILESTONES):
            goal=ch.point(*xy)
            road.credit(d,ch.point(goal.x+11,goal.y),goal)
            self.assertEqual(ch.material_limit(d),96+24*i)
            for _ in range(3):road.credit(d,goal,goal)
            self.assertEqual(ch.material_limit(d),120+24*i)
        self.assertEqual(ch.material_limit(dict(d,road_stage=600)),96)
        self.assertEqual(ch.material_limit(dict(d,street_reached=False)),64)

    def test_post_encounter_fix_stays_on_lower_road_if_resume_is_blocked(self):
        f=ch.point(4723.8,484.38)
        line=road.path(self.at,f,self.m)
        self.assertLess(line[0].y,468)
        c=Mock()
        c.grab.return_value=np.zeros((40,40),np.uint8)
        ch.checkpoint(dict(self.d,last=[4723.8,484.38],steps=77,target_reroutes=1))
        with patch.object(ch,'position',return_value=f),patch.object(trip,'exploring',return_value=True), \
                patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)), \
                patch.object(ch.paths,'failed',return_value=[dict(x=4774,y=458,radius=25,kind='fight')]), \
                patch.object(ch,'travel') as go:
            trip.run(c,self.at,'MT1','next',resume_ticket='first')
        self.assertEqual(trip.saved()['phase'],'受阻')
        self.assertEqual(trip.saved()['steps'],77)
        go.assert_not_called()
        c.walk.assert_not_called()

    def test_gold_step_requires_two_clear_frames_and_unique_target(self):
        from atlas_walk import fine_step,gold_matches
        f=replace(ch.point(5110.32,702.99),angle=76.35,count=33,error=.30)
        m=replace(self.at.db['BX0101'],id='SP3791',x=5114.6,y=705.5)
        cue=dict(color='gold',reach='near',angle=44.1)
        d=dict(mode='walk',steps=7,target=m.id,nearby=cue)
        self.assertTrue(gold_matches(f,m,cue))
        for edit in [dict(color='red'),dict(reach='far'),dict(angle=-41),dict(angle=None)]:
            self.assertFalse(gold_matches(f,m,dict(cue,**edit)))
        c=Mock()
        c.grab.side_effect=[np.full((2,2),i) for i in range(8)]
        with patch('field_runner.ready',return_value=False),patch('vision.exploring',return_value=True), \
                patch('oksp_signals.nearby',return_value=cue),patch('oksp_receipt.LocalOCR'), \
                patch.object(ui,'read_prompt',side_effect=[ui.Prompt(ui.NONE),ui.Prompt(ui.OTHER,'F','翻找'),
                                                        ui.Prompt(ui.NONE),ui.Prompt(ui.NONE)]), \
                patch('atlas_walk.inspect_stop',return_value=ch.point(5111,705)):
            fine_step(c,self.at,m,d,f)
            self.at.db['copy']=replace(m,id='copy')
            fine_step(c,self.at,m,d,f)
            c.walk.assert_not_called()
            self.at.db.pop('copy')
            fine_step(c,self.at,m,d,f)
            fine_step(c,self.at,m,d,f)
            c.walk.assert_called_once()
            c.tap.assert_not_called()
            self.assertEqual(d['steps'],8)
            self.assertTrue(d['gold_step'])

    def test_close_obstruction_logs_search_without_marking_chest(self):
        from atlas_walk import navigate
        m=self.at.db['BX0101']
        f=replace(ch.point(m.x+11,m.y),count=20,error=.32)
        c=Mock()
        d=dict(mode='walk',target=m.id,steps=0,reroutes=0)
        with patch.object(ch,'position',return_value=f),patch.object(ch,'travel',side_effect=ch.Blocked('墙')), \
                patch('atlas_cv.Locator') as loc:
            loc.return_value.stable.return_value=(f,dict(color='plain'),'翻找')
            self.assertIn('翻找',navigate(c,self.at,m,d))
            navigate(c,self.at,m,d)
            ch.travel.assert_called_once()
        self.assertFalse(d['collected'])
        self.assertFalse(d['interacted'])
        self.assertEqual(d['phase'],'受阻')
        self.assertNotIn(m.id,st.progress())
        c.tap.assert_not_called()
