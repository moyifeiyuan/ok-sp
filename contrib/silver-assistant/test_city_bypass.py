"""Local rejoin requires supported floor at both ends, not a rectangle."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import city_bypass as bypass
import city_pilot as cp
import city_routes as city
import grid_lane as lane
import grid_scout as gs
from atlas_cv import Fix
from client import Stop
from dataclasses import replace


class LocalRejoin(unittest.TestCase):
    def setUp(self):
        self.road=[[float(i),0.,20300.,0] for i in range(0,100,5)]
        self.walls=[dict(x=12.,y=0.,radius=8.)]
        self.floor=np.zeros((1,189,189),dtype=np.int16)
        self.bank=(np.array([[14.,0.,20300.]]),self.floor)
        self.enterContext(patch('city_bypass.atlas',return_value=self.bank))

    def route(self):
        return bypass.detour(self.road,self.walls)

    def test_supported_rejoin_and_resume(self):
        line=self.route()
        self.assertTrue(line and line[0][3]==5)
        self.assertEqual(line[-1],self.road[-1])
        self.assertGreater(city.summary(line)['local_bypass_px'],24)
        self.assertFalse(any(city.blocked(a,b,self.walls) for a,b in zip(line,line[1:])))
        for angle in [0,34,186]:
            here=Fix(0.,0.,angle,1.36,22,.35)
            track=cp.Track(line)
            for n in range(130):
                if n==6:
                    saved=track.cursor
                    track=cp.Track(self.route())
                    track.cursor=saved
                action=track.step(here,self.walls,None,16.)
                if action is None:break
                key,sec,_,_=action
                dx,dy=lane.direction(here.angle+gs.KEYS.index(key)*45)
                new=replace(here,x=here.x+dx*sec*16,y=here.y+dy*sec*16)
                self.assertFalse(city.blocked((here.x,here.y),(new.x,new.y),self.walls))
                here=new
            self.assertLess(here.distance(replace(here,x=95,y=0)),1.15)

    def test_no_support_or_crossing_height_step(self):
        self.floor[:,90:92,:]=-32768
        self.assertIsNone(self.route())
        self.floor[:,90:92,:]=2100
        self.assertIsNone(self.route())

    def test_wrong_floor_even_if_xy_matches(self):
        self.floor.fill(3001)
        self.assertIsNone(self.route())

    def test_binding_rejects_new_gap_or_missing_atlas(self):
        line=self.route()
        self.floor[:,94:97,:]=-32768
        with self.assertRaises(Stop):cp.Track(line)
        with patch('city_bypass.atlas',return_value=None):
            with self.assertRaises(Stop):cp.Track(line)
            self.assertIsNone(self.route())

    def test_prefix_sweep_and_rejoin_elevation(self):
        from unittest.mock import Mock
        line=self.route()
        field=Mock()
        field.near.return_value=[1]
        field.clear.return_value=False
        self.assertFalse(bypass.clear_prefix(line,field,[]))
        field.clear.return_value=True
        self.assertTrue(bypass.clear_prefix(line,field,[]))
        self.assertTrue(field.clear.call_args.kwargs['linear'])
        roof=dict(x=line[5][0],y=line[5][1],bottom=20600,top=20900,radius=1)
        self.assertTrue(bypass.clear_prefix(line,None,[roof]))
        roof['bottom']=20350
        self.assertFalse(bypass.clear_prefix(line,None,[roof]))

    def test_gate_or_earlier_obstruction(self):
        self.walls.insert(0,dict(x=11.,y=-11.,radius=9.))
        line=self.route()
        self.assertTrue(line and max(t[1] for t in line)>8.)
        self.walls.insert(0,dict(x=11.,y=27.,radius=21.))
        self.walls.insert(0,dict(x=11.,y=-27.,radius=21.))
        self.assertIsNone(self.route())

    def test_bad_file_is_not_loaded(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'ground'
            p.write_bytes(b'wrong format')
            self.assertIsNone(bypass._read(p,(p.stat().st_size,),bypass.DIGEST,'roads','rev'))

    def test_same_cells_choose_tile_with_margin(self):
        line=self.route()
        # The first tile also covers the centreline but ends near the exit.
        earlier=[line[next(i for i,p in enumerate(line) if p[3]!=5)-1][0]-45.,0.,20300.]
        with patch('city_bypass.atlas',return_value=(np.array([earlier,[14.,0.,20300.]]),
                                                     np.repeat(self.floor,2,axis=0))):
            self.assertEqual(bypass.bind(line).instance,1)

    def test_backtrack_distance_uses_real_clearance(self):
        from city_travel import reroute
        here=Fix(0.,0.,-90.,1.36,24,.18)
        track=cp.Track([[0.,0.,20300,1],[3.,0.,20300,1],[-30.,0.,20300,0]])
        d=dict(detours=0,walls=[])
        with patch('city_travel.save'):reroute(None,d,here,track)
        self.assertLessEqual(d['walls'][0]['x'],-11.5)
        self.assertEqual(d['detours'],1)

    def test_clear_street_does_not_request_local_map(self):
        self.walls[0]['y']=12.
        self.assertIsNone(self.route())
        bypass.atlas.assert_not_called()
