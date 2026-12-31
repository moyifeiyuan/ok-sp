"""Offline checks for climbing to the western parasol."""
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock,patch
import numpy as np
from client import Stop
import atlas_job
import grid_canopy as gc
import silver_api as api
from test_map_fixture import MapCase


class CanopyTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gc.TARGET,floor='surface',x=4968,y=612.8)
        self.at.db[gc.TARGET]=self.m
        self.c=MagicMock()
        self.ticket='d'*32
        self.nodes=[gc.ch.Fix(*node,1.37,24,.33) for node in gc.NODES]

    def test_preview_and_validation(self):
        with patch.object(api,'launch') as start:
            def call(**p):return api.process(self.at,'GridCanopy',p,Event(),False,None)
            self.assertFalse(call(id=gc.TARGET)['views_configured'])
            for args in [{},{'id':'GT0002'},{'id':gc.TARGET,'jump':True}]:
                with self.assertRaises(ValueError):call(**args)
            with self.assertRaises(PermissionError):call(id=gc.TARGET,commit=True)
            start.assert_not_called()
        with self.assertRaises(Stop):gc.references()

    def test_final_message_replaces_last_sample(self):
        def finish(at,name,p,cancel,control,notify):
            notify('上伞待核验')
            return dict(stage='结束',result='已核实西侧伞面落点')
        with patch.object(api,'Atlas',return_value=self.at),patch.object(api,'process',side_effect=finish):
            bot=api.Asst()
            task=bot.append_task('GridCanopy',dict(id=gc.TARGET))
            self.assertTrue(bot.start() and bot.wait(3))
            self.assertEqual(bot.result(task)['message'],'已核实西侧伞面落点')

    def test_checkpoints_are_disjoint(self):
        for i,f in enumerate(self.nodes):
            self.assertEqual([j for j in range(8) if gc.near(f,j)],[i])
            for bad in [replace(f,count=5),replace(f,scale=1.2),replace(f,angle=165)]:
                self.assertFalse(gc.near(bad,i))

    def test_wrong_floor_and_frozen_frames(self):
        a=np.zeros((1080,1920,3),np.uint8)
        self.c.grab.return_value=a
        with patch.object(gc,'exploring',return_value=True),patch.object(gc.core,'landmark') as match:
            for hit in (False,True):
                match.return_value=hit
                with self.assertRaises(Stop):gc.check(self.c,self.nodes[7],[None]*8,7)
        self.c.walk.assert_not_called()

    def test_does_not_push_against_wall(self):
        c=self.c
        with patch.object(gc.ch,'position',return_value=self.nodes[0]):
            with self.assertRaises(Stop):gc.approach(c,self.nodes[0],1,MagicMock())
        c.walk.assert_called_once()

    def prepare_run(self):
        for name in ['references','cam.observer','field_runner.profile','check','approach',
                     'cam.turn','cam.drift','field_runner.ready','ch.position','held_keys']:
            obj=self.enterContext(patch('grid_canopy.'+name))
            setattr(self,name.split('.')[-1],obj)
        self.ready.return_value=False
        self.turn.return_value=replace(self.nodes[5],angle=116)
        self.check.side_effect=lambda c,f,views,i:f
        self.approach.side_effect=lambda c,f,i,save:self.nodes[i]
        self.drift.side_effect=[gc.ch.point(4942.4,616.4),self.nodes[6]]

    def test_single_jump_and_ticket(self):
        self.prepare_run()
        self.position.side_effect=[self.nodes[0],self.nodes[7]]
        gc.run(self.c,self.at,self.ticket)
        self.assertEqual(self.approach.call_count,5)
        self.assertEqual(self.check.call_count,8)
        self.assertEqual([args.args[1] for args in self.held_keys.call_args_list],['WD',' '])
        self.assertEqual(atlas_job.outcome('gridcanopy',gc.TARGET,self.ticket),'结束')
        self.assertEqual(atlas_job.outcome('gridcanopy',gc.TARGET,'other'),'目标未达')
        self.assertFalse(gc.record()['solved'] or gc.record()['collected'] or gc.st.progress())

    def test_pillar_detour_has_only_one_side_step(self):
        self.prepare_run()
        pillar=replace(self.nodes[6],x=4946,y=619.5)
        self.position.side_effect=[pillar,self.nodes[7]]
        self.drift.side_effect=[gc.ch.point(4942.4,616.4),pillar,gc.ch.point(4940,621.5),self.nodes[6]]
        gc.run(self.c,self.at,self.ticket)
        self.assertEqual(gc.record()['start_node'],8)
        self.assertEqual(self.drift.call_count,4)
        self.turn.assert_not_called()
        self.assertEqual(self.held_keys.call_count,2)

    def test_unknown_landing_rechecks_without_second_jump(self):
        self.prepare_run()
        self.position.side_effect=[self.nodes[6],Stop('F9'),self.nodes[6],self.nodes[7]]
        with self.assertRaises(Stop):gc.run(self.c,self.at,self.ticket)
        self.assertEqual(atlas_job.outcome('gridcanopy',gc.TARGET,self.ticket),'待核验')
        with self.assertRaises(Stop):gc.run(self.c,self.at,'f'*32)
        gc.run(self.c,self.at,'e'*32)
        self.assertEqual(self.held_keys.call_count,2)
        self.assertTrue(gc.complete(gc.record(),'e'*32))
