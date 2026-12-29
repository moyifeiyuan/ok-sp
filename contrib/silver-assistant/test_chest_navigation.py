"""Local synthetic tests. Never send input or read player data."""
import threading
from unittest.mock import MagicMock,patch
import numpy as np
from test_map_fixture import MapCase
import chest_run as cr
import chest_routes as paths
import field_runner
from silver_api import process
from atlas_store import write_json
from vision import Word
from client import Stop

class NavigationTests(MapCase):
    def setUp(self):
        super().setUp()
        self.f=cr.point(260,205)
        self.m=self.at.db['BX0101']

    def test_default_uses_cost_and_honours_order_and_resume(self):
        a,b=self.m,self.at.db['BX0102']
        def route(f,m,blocks):
            return [cr.point(260,350),m] if m==a else [b]
        with patch.object(cr,'itinerary',side_effect=route):
            self.assertEqual(cr.choose_target(self.at,[a,b],{},self.f,{'ids':[]}),b)
            self.assertEqual(cr.choose_target(self.at,[a,b],{},self.f,{'ids':[a.id,b.id]}),a)
            d={'ids':[],'phase':'寻路','target':a.id}
            self.assertEqual(cr.choose_target(self.at,[a,b],{},self.f,d),a)

    def test_preview_only(self):
        write_json(self.world/'上次定位.json',dict(x=260,y=205,at=123))
        with patch('silver_api.launch') as start:
            data=process(self.at,'ChestRun',{'ids':['BX0102','BX0101']},threading.Event(),False,None)
        self.assertEqual([r['id'] for r in data['route']['choices']],['BX0102','BX0101'])
        self.assertEqual(data['route']['at'],123)
        self.assertFalse(cr.STATE.exists())
        start.assert_not_called()

    def test_unreachable_not_selected(self):
        with patch.object(cr,'itinerary',return_value=[]):
            self.assertIsNone(cr.choose_target(self.at,[self.m],{},self.f,{'ids':[]}))

    def test_exit_only(self):
        wall=[dict(x=255,y=205)]
        self.assertFalse(paths.obstructed(self.f,[cr.point(280,205)],wall))
        self.assertTrue(paths.obstructed(self.f,[cr.point(235,205)],wall))
        self.assertTrue(paths.obstructed(self.f,[cr.point(280,205),cr.point(260,205)],wall))

    def test_start_covered_by_estimated_tower_wall(self):
        grid=np.ones((50,50))
        f=cr.point(73,121)
        wall=[dict(x=74,y=118,radius=6)]
        with patch.object(paths,'cost_grid',return_value=grid):
            for x,y in [(80,108),(69,81),(98,83)]:
                m=cr.point(x,y)
                line=paths.plan(f,m,wall)
                self.assertTrue(line)
                self.assertFalse(paths.obstructed(f,line,wall))
                self.assertEqual(line[-1],m)
            self.assertFalse(paths.plan(f,cr.point(74,118),wall))
            self.assertFalse(paths.plan(f,cr.point(92,80),wall+[dict(x=70,y=130,radius=18)]))

    def test_shorten_without_cutting_terrain(self):
        weights=np.ones((60,60))
        weights[25,34]=200
        with patch.object(paths,'cost_grid',return_value=weights):
            route=paths.plan(self.f,self.m,[])
            self.assertEqual(route[-1],self.m)
            self.assertLess(sum(paths.segment_cost(a,b,weights) for a,b in zip([self.f]+route,route)),80)

    def test_endpoint_shadow_and_flank(self):
        m=self.m
        wall=[dict(x=308,y=205)]
        f=cr.Fix(296,212,0,1,23,.4)
        line=cr.itinerary(f,m,wall)
        self.assertTrue(line)
        self.assertLessEqual(line[-1].distance(m),6.1)
        key=cr.ledge_direction(f,m,wall)
        self.assertEqual(key,'W')
        alt=cr.flank(f,m,key,wall)
        self.assertEqual(len(alt),3)
        self.assertFalse(paths.obstructed(f,alt,wall))
        self.assertLess(alt[0].x,f.x)
        d={'alternate':'绕过近处台阶','remaining_side':[[p.x,p.y] for p in alt],'target':m.id}
        self.assertEqual(cr.continuing_side(d,f,m,wall),alt)

    def test_no_way_through_full_block(self):
        self.assertFalse(cr.planned(self.f,self.m,[dict(x=300,y=205)]))

    def test_stall_memory(self):
        self.assertTrue(cr.looping([[4,8],[14,7]]*4))
        self.assertTrue(cr.looping([[50,52]]*7))
        self.assertFalse(cr.looping([[x,2] for x in range(12)]))

    def test_exhaustion_and_standby(self):
        rng=np.random.default_rng(12)
        refs={k:rng.integers(0,255,(14,14,3),np.uint8)
              for k in ('active','standby','digit','active2','standby2','digit2')}
        a=np.zeros((1080,1920,3),np.uint8)
        a[795:809,182:196]=refs['standby'].mean(2,keepdims=True).astype('uint8')
        a[820:834,176:190]=refs['digit']
        a[902:916,110:124]=refs['standby2']
        a[927:941,99:113]=refs['digit2']
        with patch.object(field_runner,'exploring',return_value=True):
            self.assertEqual(field_runner.state(a,refs),'2')
            a[902:916,110:124]=refs['active2']
            self.assertEqual(field_runner.state(a,refs),'active2')
            a[:]=0
            self.assertEqual(field_runner.state(a,refs),'')

    def test_exhausted_active_four_requires_local_profile(self):
        rng=np.random.default_rng(82)
        refs={k:rng.integers(0,255,(24,25,3),np.uint8) for k in
              ('active','standby','digit','active2','standby2','digit2')}
        a=np.zeros((1080,1920,3),np.uint8)
        for y,x,k in [(790,181,'standby'),(894,102,'standby2')]:
            gray=rng.integers(0,220,(24,25,1),np.uint8)
            refs[k]=gray+rng.integers(0,31,(24,25,3),np.uint8)
            a[y:y+24,x:x+25]=gray
        fallback={k:rng.integers(0,255,(50,57,3),np.uint8) for k in ('active4','standby4')}
        a[852:902,266:323]=fallback['active4']
        with patch.object(field_runner,'exploring',return_value=True):
            self.assertEqual(field_runner.state(a,refs),'')
            refs.update(fallback)
            self.assertEqual(field_runner.state(a,refs),'active4')
            self.assertEqual(field_runner.state(a,dict(refs,standby4=refs['active4'])),'')
            a[790:814,181:206]=0
            self.assertEqual(field_runner.state(a,refs),'')
        np.savez(field_runner.profile(),**refs)
        c=MagicMock()
        with patch.object(field_runner,'state',side_effect=['active4','active4']):
            self.assertFalse(field_runner.ready(c))
        with patch.object(field_runner,'state',side_effect=['active4','']):
            with self.assertRaises(Stop):field_runner.ready(c)
        c.tap.assert_not_called()

    def test_runner_switch_then_verify_no_retry(self):
        np.savez(field_runner.profile(),**{k:np.zeros(1) for k in
            ('active','standby','digit','active2','standby2','digit2')})
        c=MagicMock()
        with patch.object(field_runner,'state',side_effect=['2','2','2','active2','active2']):
            self.assertTrue(field_runner.ready(c))
        c.tap.assert_called_once_with('2')
        with patch.object(field_runner,'state',return_value=''):
            with self.assertRaises(Stop):field_runner.ready(c)
        c.tap.assert_called_once()

    def test_crystal_crop_needs_agreement_and_keeps_digits(self):
        a=np.zeros((1080,1920,3),np.uint8)
        a[405:413,1786:1828]=255
        def word(s):return [Word(s,1800,410)]
        with patch.object(cr,'words',side_effect=[word('x50'),[],word('x50'),[]]) as ocr:
            self.assertEqual(cr.crystal_quantity(a,410),50)
            self.assertGreater(ocr.call_args.args[1][2],1828)
        with patch.object(cr,'words',side_effect=[word('x5'),word('x50'),word('x5'),[]]):
            self.assertEqual(cr.crystal_quantity(a,410),-1)
        with patch.object(cr,'words',side_effect=[word('x5'),[],[],[]]):
            self.assertIsNone(cr.crystal_quantity(a,410))
