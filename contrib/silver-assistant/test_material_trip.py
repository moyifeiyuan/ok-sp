"""Offline synthetic objects and frames only."""
from dataclasses import replace
import threading
from unittest.mock import Mock, patch

import numpy as np

import atlas_store as store
import chest_run as ch
from client import Stop
import material_map as mm
import material_trip as mt
import material_route as route
import collection
import oksp_chest as ui
import silver_api
from test_map_fixture import MapCase


class MaterialTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m = replace(self.at.db['BX0101'],id='MT1',name='小罐螺',item='material')
        self.at._materials = {'MT1': self.m, 'MT2':replace(self.m,id='MT2',name='鲜奶',uncertain=True),
                              'MT3':replace(self.m,id='MT3',name='可回收白砂',uncertain=True)}
        self.frame=np.zeros((1080,1920,3),dtype=np.uint8)
        self.other=self.frame.copy()
        self.other[14,15]=5

    def call(self,p,allow=False):
        return silver_api.process(self.at,'Gather',p,threading.Event(),allow,lambda _:None)

    def test_overlay_does_not_change_progress_or_legacy_filters(self):
        self.assertEqual(len(self.at.around(0,0,'采集物')),3)
        self.assertEqual(len(self.at.around(0,0,'突破材料')),2)
        self.assertEqual(self.at.around(0,0,'小罐螺'),[self.m])
        self.assertNotIn(self.m,self.at.around(0,0,'收集'))
        self.assertNotIn('MT1',self.at.db)
        self.assertFalse(self.m.walkable)
        data=self.call({})
        self.assertEqual(data['candidates'],1)
        self.assertEqual(data['breakthrough'],2)
        self.assertFalse(store.progress())

    def test_preview_requires_control_to_move(self):
        with patch('silver_api.launch') as go:
            self.assertTrue(self.call({'id':'MT1'})['preview'])
            for p in [{'id':'MT2'},{'id':'MT3'},{'id':'BX0101'},{'commit':True},{'id':[]},
                      {'id':'MT1','via':[]},{'id':'MT1','commit':1}]:
                with self.assertRaises(ValueError):
                    self.call(p,True)
            with self.assertRaises(PermissionError):
                self.call({'id':'MT1','commit':True})
            go.assert_not_called()

    def test_table_link_filters_multi_drop_and_wrong_actor(self):
        data={'c_interactingobjectentrytable':{'5':{'InteractingActorTypeID':10,'StateLoaderTypeID':30}},
              'c_interactingactortypetable':{'10':{'TargetActorPath':'/A/BP_InteractableActorCollectableNormal_Test'}},
              'c_interactingobjecttypetable':{'30':{}},'c_itemuitable':{'32':{'Name':2}},
              'p_droptable_system':{'6':{'FixedDrop':['32=1']}},'zh':{'2':'测试'}}
        row=dict(UUID=5,DropID=[6])
        self.assertEqual(mm.fixed(data,row),('测试',1))
        self.assertIsNone(mm.fixed(data,dict(row,DropID=[6,7])))
        self.assertIsNone(mm.fixed(data,dict(row,UUID=11)))
        for bad in [dict(FixedDrop=['32=1','32=1']),dict(SubDrops=[5],FixedDrop=['32=1']),dict(FixedDrop=['32=0'])]:
            data['p_droptable_system']['6']=bad
            self.assertIsNone(mm.fixed(data,row))

    def test_changed_table_rejected_before_decoding(self):
        path=self.tmp/'table.json'
        path.write_bytes(b'{}')
        with self.assertRaises(ValueError):mm.checked(path,'0'*64)
        self.assertTrue(mm.reason(['MT1104002','金枝槲寄生',1,0,0,1],[]))
        self.assertTrue(mm.reason(['MT1','小罐螺',1,0,0,999],[['MT2','面包',1,1,2,10]]))

    def test_two_distinct_frames_and_clear_baseline_required(self):
        seen=ui.Items(ui.SHOWN,(('小罐螺',1),))
        with patch('material_trip.exploring',return_value=True), patch.object(ui,'read_prompt',return_value=ui.Prompt(ui.NONE)) as prompt, \
                patch.object(ui,'read_items',return_value=seen) as shown:
            def check(frames,empty=True):
                return mt.read_pair(frames,'小罐螺',Mock(),empty)['verified']
            frames=[self.frame,self.other]
            self.assertTrue(check(frames))
            self.assertFalse(check(frames,False))
            self.assertFalse(check([self.frame,self.frame.copy()]))
            prompt.return_value=ui.Prompt(ui.OTHER,'F','小罐螺')
            self.assertFalse(check(frames))
            prompt.return_value=ui.Prompt(ui.NONE)
            shown.side_effect=[seen,ui.Items(ui.SHOWN,(('小罐螺',2),))]
            self.assertFalse(check(frames))
            shown.side_effect=[seen,ui.Items(ui.SHOWN,(('其他',1),))]
            self.assertFalse(check(frames))

    def test_early_sampling_preserves_only_recent_hud_rectangles(self):
        ticker=mt.LastSteps()
        frame=np.full((720,1280,4),52,np.uint8)
        for i in range(35):ticker(frame,.2*i)
        self.assertLessEqual(len(ticker.samples),14)
        recent=list(ticker.tail(8.99))
        self.assertTrue(0<len(recent)<4)
        self.assertEqual(recent[-1][411,1700,2],52)
        self.assertFalse(np.any(recent[-1][530:590,800:1160]))
        self.assertEqual(list(ticker.tail(14)),[])

    def test_interleaved_capture_cannot_vote_twice_for_a_single_strip(self):
        with patch('material_trip.exploring',return_value=True),patch.object(ui,'read_prompt',return_value=ui.Prompt()), \
                patch.object(ui,'read_items',return_value=ui.Items(ui.SHOWN,(('小罐螺',1),))):
            d=mt.read_pair([self.frame],'小罐螺',Mock(),True,[self.other])
            self.assertFalse(d['verified'])
            self.other[400,1700]=9
            d=mt.read_pair([self.frame],'小罐螺',Mock(),True,[self.other])
            self.assertTrue(d['verified'])
            self.assertEqual(d['early_votes'],1)

    def test_visit_cannot_confirm_or_touch_chest_journal(self):
        c=Mock()
        c.grab.return_value=self.frame
        f=ch.point(self.m.x,self.m.y)
        store.write_json(ch.STATE,dict(ticket='prior',pending='BX0101'))
        before=ch.STATE.read_bytes()
        with patch.object(ch,'travel',return_value=f),patch.object(ch,'position',return_value=f), \
                patch('material_trip.exploring',return_value=True),patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)):
            self.assertIn('未核实',mt.run(c,self.at,self.m.id,'mt'))
            self.assertFalse(mt.complete(mt.saved(),self.m.id,'mt'))
            self.assertEqual(mt.saved()['phase'],'已靠近')
            with self.assertRaises(Stop):mt.run(c,self.at,self.m.id,'mt')
        c.tap.assert_not_called()
        c.button.assert_not_called()
        self.assertFalse(store.progress())
        self.assertEqual(before,ch.STATE.read_bytes())

    def test_exit_uses_local_waypoints_only_inside_tight_area(self):
        m=replace(self.m,x=3910,y=540)
        self.at.db['SP2471']=replace(self.at.db['LK0001'],id='SP2471',x=3686,y=527)
        origin=ch.point(3683,526)
        path=store.WORLD/'途经点'/'SP2471.json'
        self.assertEqual(mt.passage(self.at,origin,m),[])
        store.write_json(path,[[3652,479],[3655,492],[3657,504],[3667,504],[3676,509],[3686,512],[3685,520]])
        self.assertEqual(mt.passage(self.at,origin,m)[-1].y,479)
        through=mt.passage(self.at,ch.point(3657.62,498.71),m)
        self.assertEqual([p.y for p in through],[479])
        self.assertFalse(mt.passage(self.at,ch.point(3700,530),m))
        self.assertFalse(mt.passage(self.at,origin,replace(m,x=3666)))
        with patch.object(ch.paths,'obstructed',return_value=True):
            with self.assertRaises(Stop):mt.passage(self.at,origin,m)
        store.write_json(path,[[3652,479],[3685,520]])
        self.assertFalse(mt.passage(self.at,origin,m))

    def test_garden_route_uses_only_the_nearby_street(self):
        self.at.db['SP2274']=replace(self.at.db['GT0002'],id='SP2274',floor='surface',x=3903,y=587)
        m=replace(self.m,x=3906,y=635)
        p=store.WORLD/'途经点'/'SP2274.json'
        store.write_json(p,[[3869,551],[3863,603],[3867,622],[3891,629],[3909,622],[3929,614]])
        self.assertEqual(len(mt.garden(self.at,ch.point(3873,580),m)),4)
        self.assertFalse(mt.garden(self.at,ch.point(3873,580),replace(m,y=555)))
        self.assertFalse(mt.garden(self.at,ch.point(3123,500),m))
        self.assertFalse(ch.STATE.exists())

    def test_facade_detour_needs_prior_failed_crossing(self):
        self.at.db['SP2274']=replace(self.at.db['GT0002'],id='SP2274',floor='surface',x=3903,y=587)
        m=replace(self.m,x=4318,y=614)
        f=ch.point(3966,560)
        self.assertFalse(mt.east_street(self.at,f,m))
        with patch.object(ch.paths,'failed',return_value=[dict(x=3981,y=556,radius=11)]):
            line=mt.east_street(self.at,f,m)
            self.assertGreater(len(line),8)
            self.assertLess(line[-1].y,470)
            self.assertFalse(mt.east_street(self.at,f,replace(m,x=3922)))
        self.assertFalse(ch.STATE.exists())

    def test_progress_import_keeps_pending(self):
        path=self.tmp/'marks.json'
        store.mark('BX0101','待核验')
        store.write_json(path,{'__mapRev':store.REV,'BX0101':True,'BX0102':True})
        self.assertEqual(store.import_done(path,self.at.db),1)
        self.assertEqual(store.progress()['BX0101'],'待核验')

    def test_same_ticket_different_target_and_resume(self):
        c=Mock()
        other=replace(self.m,id='MT9',x=self.m.x+8)
        self.at._materials[other.id]=other
        f=ch.point(self.m.x,self.m.y)
        c.grab.return_value=self.frame
        errors=[f,f,f,f,Stop('模拟中断')]
        with patch.object(ch,'position',side_effect=errors),patch.object(ch,'travel',return_value=f), \
                patch('material_trip.exploring',return_value=True),patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)):
            with self.assertRaisesRegex(Stop,'模拟中断'):
                route.run(c,self.at,self.m.name,2,'first')
        data=collection.load(route.FILE)
        self.assertEqual([r['target'] for r in data['rows']],['MT1'])
        self.assertEqual(data['active'],'MT9')
        with self.assertRaises(Stop):route.current(self.m.name,3)
        new=ch.point(other.x,other.y)
        with patch.object(ch,'position',return_value=new),patch.object(ch,'travel',return_value=new) as go, \
                patch('material_trip.exploring',return_value=True),patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)):
            route.run(c,self.at,self.m.name,2,'first')
            go.assert_called_once()
        data=collection.load(route.FILE)
        self.assertFalse(route.complete(data,'first'))
        self.assertEqual((data['reached'],data['verified_count']),(2,0))
        self.assertEqual([r['target'] for r in data['rows']],['MT1','MT9'])
        self.assertEqual(route.candidates(self.at,f,self.m.name,route.cooling(data),95),[])
        c.tap.assert_not_called()
        c.button.assert_not_called()
        self.assertFalse(ch.STATE.exists())
        with np.load(store.WORLD/'材料栏复核.npz',allow_pickle=False) as data:
            self.assertEqual(str(data['target']),'MT9')
            self.assertEqual(data['strip'].shape[1:],(230,255,3))

    def test_route_preview_only_valid_nearby_materials(self):
        store.write_json(store.WORLD/'上次定位.json',dict(x=300,y=205))
        self.at._materials['MT4']=replace(self.m,id='MT4',x=405)
        def request(p):
            return silver_api.process(self.at,'GatherRoute',p,threading.Event(),False,lambda _:None)
        with patch('silver_api.launch') as launch:
            self.assertEqual(request(dict(material=self.m.name))['choices'],['MT1'])
            with self.assertRaises(PermissionError):request(dict(material=self.m.name,commit=True))
            for p in [{},dict(material='红茶'),dict(material=self.m.name,count=True),
                      dict(material=self.m.name,count=7),dict(material=self.m.name,id='MT1')]:
                with self.assertRaises(ValueError):request(p)
            launch.assert_not_called()

    def test_ui_materials_only_start_special_worker(self):
        self.prepare_ui()
        import atlas_ui
        r=atlas_ui.tk.Tk()
        r.withdraw()
        try:
            app=atlas_ui.App(r)
            app.kind.set('突破材料')
            app.reload()
            self.assertEqual(len(app.rows),2)
            app.selected=self.m
            with self.assertRaises(Stop):app.setmark('已确认')
            with patch.object(app,'poll'),patch('atlas_ui.launch') as launch:
                app.run('gather')
                launch.assert_called_once_with('gather','MT1',[])
        finally:
            r.destroy()
