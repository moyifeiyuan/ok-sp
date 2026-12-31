"""Synthetic cross-floor links. No map files, desktop input or reward writes."""
import json,hashlib,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import city_stairs as stairs
import city_pilot as pilot
import city_routes as city
import city_chest as chest
import city_travel as travel
from client import Stop


class StairTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('city_routes.panels',return_value=[]))
        self.graph=city.Streets(np.array([[0,0,0],[5,0,0]],float),np.array([[0,1,0]]),np.arange(2))
        self.points=[[5+i*.25,0.,min(100,i*4.),8 if i<15 else 7] for i in range(81)]
        self.row=dict(anchor=1,points=self.points)
        h=np.zeros((161,161),dtype=np.int16)
        goal=np.zeros_like(h,bool)
        goal[80,80]=True
        chart=self.chart=chest.Approach('BX0101',(25.,0.,100),h,goal,h,h)
        self.args=(self.row,self.graph,chart,[])

    def test_round_trip(self):
        road=stairs.enter(self.graph,(0.,0.),None,[],[],self.chart,self.row)
        self.assertEqual(road[-1],[25.,0.,100.,4])
        line=stairs.leave(self.graph,SimpleNamespace(x=25.,y=0.),[],self.chart,self.row,6)
        self.assertEqual(line[-1],self.points[0])
        self.assertEqual(road[-82:-1],line[-81:][::-1])
        with patch('city_routes.coverage',return_value={}):
            for trace in [road,line]:
                result=city.summary(trace)
                self.assertEqual(result['stairs_px'],20.)
                self.assertEqual(result['stairs_probe_px'],3.75)
                self.assertFalse(result['verified'])

    def test_height_and_wall(self):
        self.assertRaises(Stop,stairs.corridor,*self.args[:-1],[dict(x=14.,y=1.,radius=1.)])
        self.points[20][2]+=20
        self.assertRaises(Stop,stairs.corridor,*self.args)

    def test_only_measured_sill_allows_a_taller_step(self):
        for q in self.points[:12]:q[2]=0
        self.points[12][2]=21
        for i,q in enumerate(self.points[13:24]):q[2]=27+6*i
        self.assertRaises(Stop,stairs.corridor,*self.args)
        self.points[11][3]=self.points[12][3]=stairs.SILL
        self.assertTrue(stairs.corridor(*self.args))
        self.points[12][2]=24
        self.assertRaises(Stop,stairs.corridor,*self.args)

    def test_handoff_coverage(self):
        self.points[-20][3]=8
        self.assertRaises(Stop,stairs.corridor,*self.args)
        self.points[-20][3]=7
        self.chart.area.feet[72,80]=False
        self.assertRaises(Stop,stairs.corridor,*self.args)

    def test_handoff_on_different_floor(self):
        for q in self.points[-22:]:q[2]+=1
        self.chart.base+=800
        self.assertRaises(Stop,stairs.corridor,*self.args)

    def test_stalled_stair_never_reanchors(self):
        track=pilot.Track(self.points)
        f=SimpleNamespace(x=6.,y=0.,angle=90.)
        d=dict(detours=0,walls=[])
        self.assertRaisesRegex(Stop,'楼梯受阻',travel.reroute,None,d,f,track)
        self.assertEqual(d,dict(detours=0,walls=[]))

    def test_speed_and_drift(self):
        track=pilot.Track(self.points)
        f=SimpleNamespace(x=9.,y=.2,angle=90.)
        self.assertLessEqual(track.step(f,[],None,16.)[1],.1)
        f.y=1.6
        self.assertRaisesRegex(Stop,'偏离楼梯',track.step,f,[],None,16.)

    def test_exit_rejected_key_does_not_overwrite_action_mask(self):
        track=pilot.Track([[i,0.,0.,6] for i in range(12)])
        track.exit_surface=(None,np.ones((8,8),bool),None)
        f=SimpleNamespace(x=0.,y=0.,angle=90.)
        with patch('grid_lane.clear',side_effect=[False,True]):
            self.assertIsNotNone(track.step(f,[],None,16.))

    def test_tamper_and_revision(self):
        temp=self.enterContext(tempfile.TemporaryDirectory())
        p=Path(temp).resolve()/'links.json'
        raw=json.dumps(dict(rev='r',graph='g',charts='c',stairs={'a':self.row})).encode()
        p.write_bytes(raw)
        key=hashlib.sha256(raw).hexdigest()
        self.assertIn('a',stairs._read(p,(len(raw),),key,'r','g','c'))
        self.assertFalse(stairs._read(p,(len(raw),),key,'r','wrong','c'))
        self.assertFalse(stairs._read(p,(len(raw),),key,'r','g','wrong'))
        p.write_bytes(raw+b' ')
        self.assertFalse(stairs._read(p,(len(raw)+1,),key,'r','g','c'))
