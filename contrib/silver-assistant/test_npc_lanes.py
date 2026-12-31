"""Use synthetic street segments only. Never start a capture or a game process."""
from dataclasses import replace
from unittest.mock import patch
from hashlib import sha256
import numpy as np
from test_map_fixture import MapCase
import chest_routes as paths
import chest_run as ch
import npc_lanes as n


class LaneTest(MapCase):
    def setUp(self):
        super().setUp()
        self.f=replace(paths.node(44,100),count=21,error=.25)
        self.m=replace(self.at.db['BX0104'],x=124,y=100,z=100,unlock_marker=False)
        self.pts=np.array([[x,100.,100.] for x in range(44,125,2)])
        self.fixture=(self.pts,['7-main-0'],[0,len(self.pts)],[False])
        self.weights=np.full((40,40),2.)
        self.old=[paths.node(84,114),self.m]
        self.panels={'door':dict(points=dict(gate=[274,224,200]))}
        self.enterContext(patch.object(paths,'cost_grid',return_value=self.weights))
        self.enterContext(patch('gate_route.index',return_value=self.panels))

    def test_compete_against_original_and_do_not_change_cached_grid(self):
        with patch.object(n,'index',return_value=self.fixture),patch.object(paths,'plan',return_value=self.old):
            street=n.streets(self.f)[0]
            self.assertFalse(street['verified'])
            self.assertEqual(street['lane'],'7-main-0')
            result=ch.planned(self.f,self.m,[])
            self.assertEqual(result[-1],self.m)
            self.assertLess(n._cost(self.f,result,self.weights),n._cost(self.f,self.old,self.weights))
            self.assertIsNone(n.suggest(self.f,self.m,[self.m],[]))
            self.assertTrue((self.weights==2).all())
            self.assertIsNone(n.suggest(self.f,self.m,[],[]))

    def test_other_height_break_in_track_or_different_lane_never_join(self):
        elevated=self.pts.copy()
        elevated[:,2]+=450
        gap=self.pts.copy()
        gap[16:,0]+=6
        size=len(self.pts)
        for tracks in ((np.vstack((self.pts,elevated)),['a','b'],[0,size,2*size],[False,False]),
                       (gap,['a'],[0,size],[False]),
                       (self.pts,['a','b'],[0,10,size],[False,False])):
            with patch.object(n,'index',return_value=tracks):
                self.assertIsNone(n.suggest(self.f,self.m,self.old,[]))

    def test_no_alternative_through_door_or_known_wall(self):
        with patch.object(n,'index',return_value=self.fixture):
            blocked=[dict(x=84,y=100,radius=18)]
            self.assertIsNone(n.suggest(self.f,self.m,self.old,blocked))
            self.panels['door']['points']['gate']=[84,100,101]
            self.assertIsNone(n.suggest(self.f,self.m,self.old,[]))
            self.panels.clear()
            self.assertIsNone(n.suggest(self.f,self.m,self.old,[]))

    def test_not_an_authority_for_unverified_locked_or_upper_targets(self):
        with patch.object(n,'index') as index:
            for change in (dict(uncertain=True),dict(floor='indoor'),dict(access='upper'),dict(z=None),
                           dict(unlock_marker=True),dict(unlock_marker=None)):
                m=replace(self.m,**change)
                self.assertIsNone(n.suggest(self.f,m,[m],[]))
            self.assertIsNone(n.suggest(replace(self.f,count=10),self.m,self.old,[]))
            index.assert_not_called()

    def test_integrity_revision_and_missing_fall_back(self):
        root=self.tmp
        path=root/n._NAME
        with patch.object(n.st,'BASE',root),patch.object(n.st,'REV','demo'):
            self.assertIsNone(n.index())
            np.savez(path,rev='demo',keys=['x'],points=self.pts,offsets=[0,len(self.pts)],rings=[False])
            with patch.object(n,'_DIGEST',sha256(path.read_bytes()).hexdigest()):
                self.assertEqual(n.streets(self.f)[0]['lane'],'x')
                with patch.object(n.st,'REV','old'):
                    self.assertFalse(n.streets(self.f))
                path.write_bytes(path.read_bytes()+b'!')
                self.assertIsNone(n.index())

    def test_wrap_only_when_explicitly_closed(self):
        pts=np.arange(12).reshape((4,3))
        self.assertEqual(len(list(n._arcs(pts,1,3,0,4,False))),1)
        arcs=list(n._arcs(pts,1,3,0,4,True))
        self.assertEqual(arcs[1][:,0].tolist(),[3,0,9])
        self.assertEqual(list(n._arcs(pts,3,1,0,4,True))[1][:,0].tolist(),[9,0,3])
