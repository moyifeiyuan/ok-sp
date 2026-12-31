"""Synthetic street approaches only. No desktop capture or game input."""
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import hashlib,tempfile,unittest
import numpy as np

from client import Stop
import city_approach as trial
import city_chest as cc
import city_routes as city
import city_pilot as pilot
import city_travel as travel


class TestProbeApproach(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('city_routes.panels',return_value=[]))
        h=np.zeros((101,101),np.int16)
        goal=np.zeros_like(h,bool)
        goal[44,50]=True
        cost=np.full_like(h,np.inf,dtype=float)
        cost[:45,50]=np.arange(44,-1,-1)
        pred=np.zeros_like(h,np.int32)
        pred[:44,50]=np.arange(1,45)*101+50
        chart=self.chart=cc.Approach('BX0101',[125.6,300.,500],h,goal,cost,pred)
        chart.plane='plane'
        chart.observed=np.zeros_like(h,bool)
        self.nodes=np.array([[100.+i*.512,300.,500] for i in [8,17,26,36]])
        self.edges=np.array([[i,i+1,0]for i in range(3)])
        self.graph=city.Streets(self.nodes,self.edges,np.arange(4))

    def test_handoff_enters_on_connected_edges(self):
        edges,safe=trial.handoffs(self.chart,self.graph,[])
        self.assertIn(0,edges)
        self.assertEqual(edges[0][1],[(1,0),(2,0)])
        self.assertNotIn(3,edges)
        line=trial.enter(self.chart,self.graph,(103.,300.),500.,[],[])
        self.assertEqual(line[-1][3],4)
        self.assertTrue(self.chart.near(SimpleNamespace(x=line[-1][0],y=line[-1][1])))
        desc=trial.describe(line,None,self.chart)
        self.assertGreater(desc['local_trial_px'],0.)
        self.assertEqual(desc['local_estimated_px'],desc['local_trial_px'])

    def test_partial_overlap_uses_only_a_continuous_open_edge(self):
        p=np.array([[100.+i*.512,300.,500.] for i in [8,23.75,60]])
        g=city.Streets(p,self.edges[:2],np.arange(3))
        paths,_=trial.handoffs(self.chart,g,[])
        self.assertIn(0,paths)
        q=paths[0][1][-1][0]
        self.assertGreaterEqual(q[0]-p[0,0],8.1)
        self.assertLessEqual(q[0]-p[1,0],2.)
        line=trial.enter(self.chart,g,(103.,300.),500.,[],[])
        self.assertIn([*q,0],line)
        for edge in (0,1):
            g.fixed_ban={edge}
            self.assertFalse(trial.handoffs(self.chart,g,[])[0])
        g.fixed_ban=set()
        g.p[2,2]+=1000
        self.assertFalse(trial.handoffs(self.chart,g,[])[0])

    def test_disconnected_and_unknown_connectors(self):
        self.edges[1,2]=3
        graph=city.Streets(self.nodes,self.edges,np.arange(4))
        self.assertEqual(trial.handoffs(self.chart,graph,[])[0],{})
        self.assertRaises(Stop,trial.enter,self.chart,graph,(103.,300.),None,[],[])

    def test_overlapping_xy_is_not_same_floor(self):
        self.nodes[1,2]+=200
        graph=city.Streets(self.nodes,self.edges,np.arange(4))
        self.assertFalse(trial.handoffs(self.chart,graph,[])[0])

    def test_wall_blocks_entrance(self):
        wall=dict(x=116.,y=300.,radius=1.2)
        self.assertFalse(trial.handoffs(self.chart,self.graph,[wall])[0])

    def test_source_metrics_separate_from_entry(self):
        self.chart.observed[:]=True
        line=[[109.,300.,500.,6],[110.,300.,500.,6],[125.,300.,500.,0]]
        self.assertEqual(trial.describe(line,self.chart,None),dict(local_trial_px=1.,local_estimated_px=0.))
        self.assertEqual(trial.describe(line,None,self.chart)['local_trial_px'],0.)

    def test_probe_limits_and_stall(self):
        t=pilot.Track([[108.+i*.512,300.,500.,4] for i in range(30)])
        t.trial_entry=True
        f=SimpleNamespace(x=108.,y=300.,angle=90.)
        self.assertLessEqual(t.step(f,[],self.chart.local([]),16.)[1],.10)
        d=dict(detours=0,walls=[])
        self.assertRaisesRegex(Stop,'试探受阻',travel.reroute,None,d,f,t)
        self.assertEqual(d['walls'],[])
        f.y+=2.5
        self.assertRaisesRegex(Stop,'偏离',t.step,f,[],self.chart.local([]),16.)

    def test_street_speed_before_probe_and_after_exit(self):
        for tags in [[0]*27+[4]*4,[6]*3+[0]*28]:
            t=pilot.Track([[i,0.,0.,tag] for i,tag in enumerate(tags)])
            t.trial_entry=t.trial_exit=True
            if tags[0]==6:t.cursor=3.
            t.locate(SimpleNamespace(x=17.,y=0.))
            self.assertEqual(t.cursor,17.)

    def test_parallel_section_does_not_steal_fix(self):
        t=pilot.Track([[0.,0.,500.,4],[9.,0.,500.,4],[9.,1.,500.,4],[0.,1.,500.,4]])
        t.trial_entry=True
        t.locate(SimpleNamespace(x=1.,y=1.))
        self.assertLess(t.cursor,2.)

    def test_archive_mismatch(self):
        wd=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path=wd/trial.FILE
        a=self.chart
        np.savez_compressed(path,rev='test',graph='r',charts='c',keys=[a.key],planes=[a.plane],
            origins=[[a.x,a.y,a.z]],height=[a.area.h-32768],goal=[a.goal],cost=[a.cost],
            pred=[a.pred],observed=[a.observed])
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        def load(graph='r',charts='c'):
            return trial._read(path,(path.stat().st_size,),'test',graph,charts,digest,cc.Approach)
        self.assertEqual(load()[a.key].plane,'plane')
        self.assertFalse(load(graph='changed'))
        self.assertFalse(load(charts='changed'))
        path.write_bytes(raw+b'x')
        self.assertFalse(load())

    def test_supplement_does_not_invalidate_base_routes(self):
        prev=cc.context('BX0102')
        with patch.object(trial,'supplement',return_value={'BX0101':self.chart}):
            self.assertIn(trial.EXTRA_DIGEST,cc.context('BX0101')['instance'])
            self.assertIn(trial.EXTRA_DIGEST,cc.context('BX0102','BX0101')['instance'])
            self.assertEqual(prev,cc.context('BX0102'))

    def test_link_version_bound_in_both_directions(self):
        with patch.object(trial,'load',return_value={'BX0101':self.chart}):
            self.assertIn(trial.DIGEST,cc.context('BX0101')['instance'])
            self.assertIn(trial.DIGEST,cc.context('BX0102','BX0101')['instance'])
            self.assertNotIn(trial.DIGEST,cc.context('BX0102')['instance'])
