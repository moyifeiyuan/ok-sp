import unittest
from unittest.mock import patch
import json
import numpy as np
import atlas_store as st
import grid_pickup as gp
import grid_transfer as gt


class ArcTest(unittest.TestCase):
    def test_clear(self):
        self.assertTrue(gt.arc(np.empty((0,4)),[0,0],[20,0],90,[0,20]))

    def test_core_at_landing(self):
        self.assertFalse(gt.arc(np.empty((0,4)),[0,0],[20,0],90,[20,0]))

    def test_capsule(self):
        for y,expected in ((3,False),(4,True)):
            pole=np.array([[10,y,gt.LOW,gt.HIGH+200]])
            self.assertEqual(gt.arc(pole,[0,0],[20,0],90,[0,20]),expected)

    def test_ceiling_and_peak(self):
        roof=np.array([[5,0,gt.HIGH+260,gt.HIGH+265]])
        self.assertFalse(gt.arc(roof,[0,0],[20,0],90,[0,20]))
        self.assertTrue(gt.arc(roof,[0,0],[20,0],45,[0,20]))

    def test_bounds(self):
        for end in ([0,0],[gt.C,0]):
            self.assertFalse(gt.arc(np.empty((0,4)),[0,0],end,90,[0,20]))


@unittest.skipUnless((st.BASE/gt.FILE).is_file(),'本机高台地形未安装')
class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(st.BASE/gt.FILE) as db:
            cls.site=gt.Site(db,[])
            cls.data=dict(id='SP2306',instance=11261002,points=dict(zip(gt.NAMES,db['config'].tolist())))
        cls.pin=dict(phase='held',source='a',confirmed='b',deck=gp.DIGEST,observer='c',hook_source='d')
        cls.record=dict(cls.pin,phase='已握持核心',ticket='b',gripped=True,confirmed_frames=2,solved=False,
                        collected=False,held_yaw=-136,position=[2410.2346,2347.9391])

    def query(self,walls=(),**kw):
        r=gt.preview(self.data,walls,gp.DIGEST,gp.FORWARD,gp.RIGHT,**kw)
        self.assertFalse(r['verified'] or r['executable'] or r['inputs'] or r['solved'])
        return json.loads(json.dumps(r,allow_nan=False))

    def test_continuity(self):
        q=self.query()['route']
        self.assertEqual(q['upper'][-1],q['takeoff'][0])
        self.assertEqual(q['landing'],q['approach'][0])
        self.assertEqual(len(q['tested_landings']),5)
        self.assertLess(q['seat_error_cm'],15)
        self.assertFalse(q['pickup_clear'])
        self.assertGreater(q['takeoff'][-1][2]-q['landing'][2],900)

    def test_subcell_fence(self):
        self.assertLess(gt.rail_margin((15,-14),(-3,-32),135),0)
        self.assertLess(gt.rail_margin((18,-12),(-3,-32),90),0)
        q=self.query()['route']
        self.assertGreaterEqual(q['rail_margin_cm'],10)
        self.assertEqual(q['tested_peaks_cm'],[145,155,165])
        with patch.object(gt,'rail_margin',return_value=0):
            self.assertFalse(self.query()['available'])

    def test_walk_off_not_jump(self):
        self.assertFalse(gt.arc(self.site.spans,[15,-14],[-3,-32],0,[3,-18]))
        self.assertTrue(gt.arc(self.site.spans,[18,-12],[-3,-32],155,[4,-22]))

    def test_wall(self):
        for p in ('drop','landing'):
            x,y,_=self.query()['route'][p]
            self.assertFalse(self.query([dict(x=x,y=y,radius=2)])['available'])
        self.assertFalse(self.query([dict(x=0,y=0,radius=-1)])['available'])

    def test_lost_lower_floor(self):
        with patch.object(self.site,'floor',np.zeros_like(self.site.floor)):
            self.assertIsNone(self.site.solve(gp.FORWARD,gp.RIGHT))

    def test_thin_wire_and_release(self):
        q=self.query()['route']
        self.assertGreaterEqual(q['shaft_min_cm'],85)
        self.assertEqual(q['release_yaw'],-90)
        seed=self.site.seeds[0].copy()
        seed[-1]=62
        self.assertIsNone(self.site.first(seed,9.59,2.21))
        p=np.array(q['upper'][-1][:2])+gt.vector(q['release_yaw'])*q['extend_cm']*gt.PITCH/20
        self.assertLess(np.linalg.norm(p-q['drop'][:2]),.0001)

    def test_receipt(self):
        d=self.query(pin=self.pin,record=self.record)
        self.assertEqual(d['origin'],'握持回执')
        self.assertEqual(d['route']['upper'][0][:2],self.record['position'])

    def test_unverified(self):
        for row in (None,dict(self.record,ticket='wrong'),dict(self.record,held_yaw=-67),
                    dict(self.record,position=[500,500]),dict(self.record,observer='old'),
                    dict(self.record,held_yaw=None),dict(self.record,confirmed_frames=1)):
            self.assertFalse(self.query(pin=self.pin,record=row)['available'])
        self.assertFalse(self.query(pin=dict(self.pin,phase='issued'),record=self.record)['available'])

    def test_map_conflict(self):
        with patch.dict(self.data['points'],seated=[1,1,1]):
            self.assertFalse(self.query()['available'])
        with patch.object(gt,'DIGEST','invalid'):
            self.assertFalse(self.query()['available'])
        with patch.object(gt,'FILE','missing-terrain-transfer.npz'):
            self.assertFalse(self.query()['available'])
