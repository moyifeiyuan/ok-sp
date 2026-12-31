import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import atlas_store as st
import grid_launch as launch
import grid_transfer as gt
import grid_platform as platform
import grid_podium as podium
import grid_pickup as gp
import grid_lane as lane
from atlas_cv import Fix
from client import Stop


class JumpBounds(unittest.TestCase):
    def test_fence(self):
        for start,span,error in launch.PROFILES:
            m=launch.margin(start,span,error,gt.altitude,gt.HIGH)
            self.assertGreater(m,10)
            self.assertLess(launch.margin(start,span,error,gt.altitude,gt.HIGH,90),0)
            self.assertLess(launch.margin(start,span,40,gt.altitude,gt.HIGH),0)
        self.assertLess(launch.margin((15,-14),509,0,gt.altitude,gt.HIGH),0)

    def test_envelope(self):
        for start,span,error in launch.PROFILES:
            mask=launch.band(gt.GRID,start,span-25,span+85,error)
            for angle in (-46.5,-45,-43.5):
                for length in (span-25,span+25,span+85):
                    for a in range(0,360,15):
                        p=start+(gt.vector(angle)*length+gt.vector(a)*error)/20
                        self.assertTrue(mask[gt.cells(p)])

    def test_lip_is_local(self):
        self.assertTrue(podium.Podium.edge(0,3990))
        self.assertFalse(platform.Approach.edge(0,3990))
        self.assertTrue(platform.Approach.edge(2142,5766))
        self.assertFalse(podium.Podium.edge(2142,5766))
        self.assertFalse(podium.Podium.edge(0,3989))


@unittest.skipUnless((st.BASE/gt.FILE).is_file(),'本机高台地形未安装')
class Landing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at=st.Atlas()
        cls.box=cls.at.db['SP3844']
        cls.other=cls.at.db['SP2086']
        with np.load(st.BASE/gt.FILE) as db:cls.site=gt.Site(db,[])
        with patch.object(st,'progress',return_value={}):
            data=gp.gs.layout(cls.at.db['SP2306'])
            cls.result=gt.preview(data,[],gp.DIGEST,gp.FORWARD,gp.RIGHT,atlas=cls.at)

    def test_staging(self):
        q=self.result['route']
        profile=q['launch']
        self.assertFalse(profile['calibrated'] or profile['executable'])
        run=q['takeoff'][profile['runup_index']:]
        self.assertEqual(len(run),4)
        np.testing.assert_allclose(np.diff(np.array(run)[:,:2],axis=0),-gt.PITCH,atol=.0001)
        self.assertEqual(profile['range_cm'],[600,650])
        self.assertEqual(profile['rest_cells'],39)
        self.assertEqual(profile['facing'],q['release_yaw'])

    def test_rest_steps(self):
        q=self.result['route']
        next_step={tuple(p):tuple(t) for p,t in q['rest_steps']}
        roots=set(map(tuple,q['approach']))
        self.assertFalse(set(next_step)&roots)
        self.assertGreater(len(next_step),25)
        for p in next_step:
            seen=set()
            while p in next_step:
                self.assertNotIn(p,seen)
                seen.add(p)
                self.assertAlmostEqual(np.linalg.norm(np.subtract(p,next_step[p])),gt.PITCH)
                p=next_step[p]
            self.assertIn(p,roots)

    def test_brake_gap(self):
        start,span,error=launch.PROFILES[0]
        walk=self.site.floor.copy()
        idx=gt.cells(start+gt.vector(-45)*(span+80)/20)
        self.assertTrue(walk[idx])
        walk[idx]=False
        self.assertIsNone(launch.contains(gt.GRID,self.site,walk,start,span,error,
                                        [4,-22],gt.altitude,gt.HIGH,gt.LOW))

    def test_no_invented_support(self):
        spans=self.site.spans
        with patch.object(self.site,'spans',spans[spans[:,3]!=33225.39]):
            with self.assertRaises(Stop):podium.surface(self.site)

    def test_join(self):
        q=self.result['post_shield']
        self.assertFalse(q['auto_open'] or q['executable'] or q['inputs'] or q['verified'])
        self.assertEqual(q['path'][0],self.result['route']['carry'][-1])
        self.assertEqual(q['neighbors'],['SP2086'])
        self.assertEqual(q['path'][-1][-1],33225.39)
        self.assertEqual(sum(a[-1]!=b[-1] for a,b in zip(q['path'],q['path'][1:])),1)
        self.assertGreater(self.other.dist(*q['path'][-1][:2]),11.5)

    def test_pending(self):
        m=self.at.db['SP2306']
        data=gp.gs.layout(m)
        with patch.object(st,'progress',return_value={self.box.id:'待核验'}):
            q=podium.preview(self.at,self.site,data,self.result['route'])
        self.assertFalse(q['available'] or q['auto_open'])

    def test_competing(self):
        app=podium.Podium(self.site,self.box,[replace(self.other,x=self.box.x,y=self.box.y)])
        with self.assertRaises(Stop):app.choose(self.result['route']['carry'][-1][:2],127)

    def test_pulses(self):
        q=self.result['post_shield']
        app=podium.Podium(self.site,self.box,[self.other])
        for speed in (10,16,21):
            for deg in (-2,0,2):
                f=Fix(*q['path'][0][:2],q['yaw']+deg,1.37,24,.2)
                app.face(f.angle)
                for _ in range(20):
                    if app.observe(f):break
                    key,t=app.step(f,app.route(f))
                    u,v=lane.direction(f.angle+45*platform.scout.KEYS.index(key))
                    g=replace(f,x=f.x+speed*t*u,y=f.y+speed*t*v)
                    self.assertTrue(lane.clear(app.a,app.valid,f.x,f.y,g.x,g.y,step_ok=app.edge))
                    f=g
                self.assertTrue(app.observe(f))
                self.assertGreater(self.other.dist(f.x,f.y),11)
