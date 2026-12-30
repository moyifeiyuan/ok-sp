"""Procedural glass and task-state tests. No screenshots or desktop input."""
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock,patch
import numpy as np
import atlas_job
from client import Stop
import grid_core as gc
import silver_api as api
from test_map_fixture import MapCase
from vision import Word


class CoreTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gc.TARGET,floor='surface',x=4968,y=612.8)
        self.at.db[gc.TARGET]=self.m
        self.f=gc.ch.Fix(4971,622,168,1.37,25,.32)
        self.stair=replace(self.f,x=4976,y=589)
        self.a=np.zeros((1080,1920,3),np.uint8)
        self.b=self.a.copy()
        self.b[2,1]=128
        self.c=MagicMock()
        self.ticket='3'*32

    def test_unique_glass_rim_and_gold(self):
        def glass(x):
            self.a[115:180,x-58:x+58]=(197,173,150)
            self.a[181:220,x-26:x+26]=(112,227,255)
        glass(950)
        self.assertEqual(gc.detect(self.a),(950,200))
        glass(1330)
        self.assertIsNone(gc.detect(self.a))
        self.a[:,1150:]=0
        self.a[110:201,825:864]=(197,173,150)
        self.assertIsNone(gc.detect(self.a))
        self.a[:180]=0
        self.assertIsNone(gc.detect(self.a))
        self.assertIsNone(gc.detect(self.a[:100]))

    def test_stair_identity_required(self):
        self.assertTrue(gc.below(self.stair))
        with patch.object(gc,'exploring',return_value=True):
            with self.assertRaisesRegex(Stop,'标定'):gc.ascent(self.c,self.stair,MagicMock())
        self.c.walk.assert_not_called()
        self.assertFalse(gc.below(replace(self.stair,angle=40)))
        self.assertFalse(gc.below(replace(self.stair,x=4985)))

    def test_correction_is_bounded(self):
        self.assertLess(gc.adjustment(self.f,(1210,173)).x,self.f.x)
        self.assertGreater(gc.adjustment(self.f,(900,173)).x,self.f.x)
        self.assertIsNone(gc.adjustment(self.f,(965,172)))
        with self.assertRaises(Stop):gc.adjustment(replace(self.f,x=4964),(1174,210))

    def test_inconsistent_or_duplicate_frames_stop(self):
        with patch.object(gc.ch,'position',return_value=self.f),patch.object(gc,'meters') as meters, \
                patch.object(gc,'detect',return_value=(951,211)):
            for frames,readings in [([self.a,self.b],[5,6]),([self.a]*2,[5,5]),([self.a,self.b]*2,[5,None,5,None])]:
                self.c.grab.side_effect=frames
                meters.side_effect=readings
                with self.assertRaises(Stop):gc.survey(self.c,self.f,True)
            self.c.grab.side_effect=[self.a,self.b,self.a]
            meters.side_effect=[None,5,5]
            self.assertEqual(gc.survey(self.c,self.f,True),(self.f,5,(951,211)))

    def test_conflicting_ocr_or_departure_stops(self):
        with patch.object(gc,'exploring',return_value=True),patch.object(gc.ch,'grid_departure',return_value=False) as departure, \
                patch.object(gc,'words',side_effect=[[Word('5m',110,522)],[Word('4m',110,522)]]):
            with self.assertRaisesRegex(Stop,'冲突'):gc.meters(self.a,1.5)
            departure.return_value=True
            with self.assertRaisesRegex(Stop,'离开'):gc.meters(self.a,1.5)

    def test_ui_launch_is_limited_to_this_grid(self):
        self.prepare_ui()
        import atlas_ui as ui
        r=ui.tk.Tk()
        r.withdraw()
        try:
            with patch('atlas_ui.launch') as launch:
                app=ui.App(r)
                app.selected=self.m
                app.describe()
                self.assertTrue(app.corebar.winfo_manager())
                app.path=[[12,34]]
                with self.assertRaises(Stop):app.run('gridcore')
                app.path=[]
                with patch.object(app,'poll'):app.run('gridcore')
                launch.assert_called_once_with('gridcore',self.m.id,[])
        finally:r.destroy()

    def test_preview_has_no_input(self):
        with patch.object(api,'launch') as start:
            result=api.process(self.at,'GridCore',dict(id=gc.TARGET),Event(),False,None)
            self.assertTrue(result['preview'])
            self.assertFalse(result['solved'] or result['stair_configured'])
            with self.assertRaises(ValueError):api.prepare(self.at,'GridCore',dict(id='GT0002'))
            with self.assertRaises(ValueError):api.prepare(self.at,'GridCore',dict(id=gc.TARGET,grab=True))
            with self.assertRaises(PermissionError):api.process(self.at,'GridCore',dict(id=gc.TARGET,commit=True),Event(),False,None)
            start.assert_not_called()

    def test_stairs_to_horizontal_receipt_does_not_solve(self):
        entry=replace(self.f,x=4980,y=620)
        g=replace(self.f,x=4966)
        with patch.object(gc.ch,'position',return_value=self.stair),patch.object(gc.field_runner,'ready',return_value=False), \
                patch.object(gc,'ascent',return_value=entry),patch.object(gc.cam,'drift',side_effect=[self.f,g]), \
                patch.object(gc,'survey',side_effect=[(entry,6,None),(self.f,5,(1220,180)),(g,5,(955,185))]):
            gc.run(self.c,self.at,self.ticket)
        d=gc.record()
        self.assertTrue(d['stairs'])
        self.assertEqual((d['dx'],d['dy']),(-5,-355))
        self.assertFalse(d['solved'] or d['gripped'] or d['collected'] or gc.st.progress())
        self.assertEqual(atlas_job.outcome('gridcore',gc.TARGET,self.ticket),'结束')
        self.assertEqual(atlas_job.outcome('gridcore',gc.TARGET,'old'),'目标未达')
        self.c.tap.assert_not_called()
        self.c.button.assert_not_called()
