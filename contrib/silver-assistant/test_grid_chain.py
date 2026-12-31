"""Synthetic electric puzzles. No map data, captures, input or network required."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
import threading
import numpy as np
import grid_chain as chain
import grid_signal as sig
import grid_carry as carry
from atlas_cv import Fix
import atlas_store as st
import silver_api as api
import chest_run as ch
from client import Stop
from test_map_fixture import MapCase


class Links(MapCase):
    def setUp(self):
        super().setUp()
        self.cancel=threading.Event()
        m=self.m=replace(self.at.db['GT0002'],floor='surface',x=305,y=200)
        b=self.box=replace(self.at.db['BX0104'],x=305.1,y=200,z=143,uncertain=True,unlock_marker=True)
        self.at.db.update({m.id:m,b.id:b})
        self.layout=dict(instance=41,id=m.id,at=[305,200],points=dict(
            core=[255,205,200],pedestal=[298,200,100],seated=[298,200,165],
            chest_frame=[305,200,100],light=[299,200,124]),core_views=0,base_views=0)
        self.enterContext(patch.object(chain,'table',return_value={m.id:[41,501,b.id,b.x,b.y,b.z]}))
        self.enterContext(patch('grid_scout.layout',return_value=self.layout))

    def test_binding_is_not_automatic_permission(self):
        item=chain.describe(self.at,self.m,{})
        self.assertEqual(item['chest'],self.box.id)
        self.assertFalse(item['auto_open'] or ch.eligible(self.box))
        self.assertNotIn(self.box,ch.pool(self.at,[],False))
        with patch.object(api,'launch',side_effect=AssertionError):
            for task in ('GridProof','GridView'):
                self.assertRaises(ValueError,api.prepare,self.at,task,dict(id=self.m.id,commit=True))
            data=api.process(self.at,'Puzzle',dict(id=self.m.id),self.cancel,False,None)
            self.assertEqual(data['puzzle']['grid_chain'],item)
            self.assertFalse(data['puzzle']['auto_solve'])

    def test_proximity_does_not_override_binding(self):
        for kw in [dict(z=155),dict(x=305.4),dict(unlock_marker=False),
                   dict(zone='异区'),dict(floor='indoor'),dict(item='chest_gold')]:
            self.at.db[self.box.id]=replace(self.box,**kw)
            self.assertIsNone(chain.binding(self.at,self.m))
        self.at.db[self.box.id]=self.box
        self.at.db['SP9876']=replace(self.box,id='SP9876')
        self.assertIsNone(chain.binding(self.at,self.m))
        del self.at.db['SP9876']
        self.layout['instance']=99
        self.assertIsNone(chain.binding(self.at,self.m))

    def test_ledger_requires_separate_receipt(self):
        st.mark(self.m.id,'已确认')
        st.mark(self.box.id,'已确认')
        self.assertFalse(chain.audit(self.at,self.m,self.cancel)['verified'])
        row=dict(ticket='ab',证据='双帧奖励回执',晶体=10,盎司=2000)
        st.write_json(st.WORLD/'开箱记录.json',{self.box.id:row})
        doc=dict(linked=True,recorded=True,id=self.box.id,frames=10,quantity_frames=6,
                 stage='结束',reward=dict(晶体=5,盎司=2000))
        with patch.object(ch,'audit',return_value=doc),patch.object(ch,'receipt_frames',return_value=[1]*10), \
             patch.object(sig,'prompt',return_value=True) as prompt:
            self.assertFalse(chain.audit(self.at,self.m,self.cancel)['verified'])
            doc['reward']['晶体']=10
            self.assertFalse(chain.audit(self.at,self.m,self.cancel)['verified'])
            prompt.return_value=None
            self.assertTrue(chain.audit(self.at,self.m,self.cancel)['verified'])
            self.cancel.set()
            self.assertRaises(Stop,chain.audit,self.at,self.m,self.cancel)

    def test_two_distinct_views_and_no_exit(self):
        f=Fix(305,204,-58,1.36,26,.3)
        a=np.zeros((1080,1920,3),np.uint8)
        b=a.copy()
        b[459,790]=100
        def see(second=b,pose=f):return sig.inspect(a,second,f,pose,self.layout['points'],self.box)
        self.assertRaises(Stop,see,a)
        self.assertRaises(Stop,see,b,replace(f,x=313))
        with patch.object(sig,'exploring',return_value=True),patch.object(ch,'grid_departure',return_value=True) as leave, \
                patch.object(sig,'words',return_value=[]),patch.object(sig,'prompt',return_value=None), \
                patch.object(sig,'socket',return_value=dict(clear=True,barrier=False,center=[920,502])) as hit:
            self.assertEqual(see(),'leaving')
            leave.return_value=False
            self.assertEqual(see(),'shield_absent')
            hit.return_value['clear']=False
            self.assertEqual(see(),'transition')
            hit.return_value=None
            self.assertEqual(see(),'unresolved')


class Payload(TestCase):
    def test_shift_cannot_wrap(self):
        mask=np.zeros((12,12),bool)
        mask[0,7]=True
        self.assertFalse(carry.shift(mask,1,0).any())
        self.assertTrue(carry.shift(mask,-3,1)[3,6])
        self.assertFalse(carry.shift(mask,15,0).any())

    def test_core_body_and_line_are_independent(self):
        solid=np.ones((41,41),bool)
        chart=carry.Chart(np.zeros_like(solid,dtype=np.int16),solid.copy(),solid.copy(),~solid,
                          [0,0],0,41,.5)
        valid,_=chart.corridor(10,0,[])
        self.assertTrue(valid[9,12])
        chart.free[19,12]=False
        self.assertFalse(chart.corridor(10,0,[])[0][9,12])
        chart.free[19,12]=True
        chart.ray[14,12]=False
        self.assertFalse(chart.corridor(10,0,[])[0][9,12])
        chart.ray[14,12]=True
        self.assertFalse(chart.corridor(10,0,[dict(x=7,y=6,radius=.5)])[0][9,12])
        self.assertFalse(chart.corridor(10,0,[dict(x=9.5,y=6,radius=.5)])[0][9,12])
        chart.feet[9,12]=False
        self.assertFalse(chart.corridor(10,0,[])[0][9,12])

    def test_no_corner_jump_or_floor_change(self):
        h=np.zeros((18,18),np.int16)
        valid=np.ones_like(h,bool)
        a=np.zeros_like(valid)
        b=a.copy()
        risk=a.copy()
        a[2,2]=b[16,16]=True
        def solve():return carry.connect(h,valid,a,b,risk)
        self.assertTrue(solve())
        valid[3,:]=False
        valid[:,3]=False
        self.assertFalse(solve())
        valid[:]=True
        h[10:]=1801
        self.assertFalse(solve())
        h[10:]=1800
        self.assertTrue(solve())

    def test_route_has_distinct_player_and_object_poses(self):
        free=np.ones((48,48),bool)
        chart=carry.Chart(np.zeros(free.shape,np.int16),free,free,~free,[0,0],0,41,.5)
        points=dict(core=[7.,5.,32378.],seated=[16.,16.,32378.])
        data=chart.solve(points,[],[(9,0)])
        self.assertFalse(data['verified'] or data['inputs'])
        for x,y,z,cx,cy,cz in data['path']:
            self.assertEqual((cx-x,cy-y,cz-z),(4.5,0.,118.))
        self.assertIsNone(chart.solve(points,[dict(x=16,y=16,radius=3)],[(9,0)]))
