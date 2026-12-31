"""Local simulated images and maps. Does not import the optional trainer."""
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch,Mock
import time

import numpy as np
import atlas_store as st
import chest_routes as rt
import chest_run as ch
import material_path as mp
import material_trip as mt
import nav_observe as obs
import scene_samples as scene
import oksp_chest as ui
from test_map_fixture import MapCase


class RouteTests(MapCase):
    def setUp(self):
        super().setUp()
        self.f=ch.point(120,10)
        self.m=ch.point(120,165)
        self.wall=[dict(x=x,y=80,radius=11) for x in (90,120,150)]
        self.grid=np.full((128,128),4.,np.float32)
        self.enterContext(patch.object(mp,'street_weights',return_value=self.grid))

    def test_wall_needs_three_aligned_physical_obstacles_in_any_order(self):
        for seq in permutations(self.wall):
            chain=mp.links(self.f,self.m,seq)
            self.assertGreaterEqual(len(chain),4)
            self.assertTrue(all(z['kind']=='inferred' for z in chain))
        a,b,c=self.wall
        for case in ([a,b],[a,b,dict(c,kind='fight')],[a,b,dict(c,radius=3)],
                     [a,b,dict(c,y=104)],[a,b,dict(c,x=200)]):
            self.assertFalse(mp.links(self.f,self.m,case))
        self.assertFalse(mp.links(self.f,ch.point(120,84),self.wall))

    def test_local_wall_is_volatile_and_keeps_original_target(self):
        old=time.time()-rt.TTL-1
        st.write_json(rt.WALLS,[dict(v,at=old) for v in self.wall])
        self.assertFalse(mp.plan(self.f,self.m))
        with patch.object(rt,'failed',return_value=self.wall):
            line=mp.plan(self.f,self.m)
        self.assertTrue(line)
        self.assertIs(line[-1],self.m)
        self.assertFalse(rt.obstructed(self.f,line,self.wall+mp.links(self.f,self.m,self.wall)))
        self.assertEqual(rt.failed(),[])

    def test_avenue_needs_a_wide_clear_strip_in_either_orientation(self):
        for horizontal in [True,False]:
            def point(x,y):return rt.node(x,y) if horizontal else rt.node(y,x)
            grid=self.grid.copy()
            f,m=point(100,182),point(300,180)
            self.assertFalse(mp.avenue(f,m,[],grid))
            road=grid if horizontal else grid.T
            road[9:12,8:40]=1
            line=mp.avenue(f,m,[],grid)
            self.assertTrue(mp.acceptable(f,m,line,[]))
            self.assertTrue(any(72<= (v.y if horizontal else v.x)<96 for v in line))
            p=point(190,84)
            self.assertFalse(mp.avenue(f,m,[dict(x=p.x,y=p.y,radius=25,kind='fight')],grid))

    def test_fine_search_fits_an_alley_but_does_not_cross_a_wall(self):
        f,g=ch.point(63,152),ch.point(63,44)
        blocks=[dict(x=x,y=96,radius=11) for x in [*range(2,51,12),*range(76,1024,12)]]
        self.assertFalse(rt.grid_route(f,g,blocks,self.grid))
        line=mp.narrow_exit(f,g,blocks,self.grid)
        self.assertTrue(line)
        self.assertEqual(line[-1],g)
        self.assertFalse(rt.obstructed(f,line,blocks))
        self.assertFalse(mp.narrow_exit(f,g,blocks+[dict(x=63,y=96)],self.grid))

    def test_terrace_requires_local_landmark_and_no_known_obstacle(self):
        f=ch.point(4540,526)
        m=replace(self.at.db['BX0101'],id='MT1103011',x=4586,y=567,item='material')
        self.assertFalse(mt.courtyard_stairs(self.at,f,m))
        self.at.db['SP2439']=replace(m,id='SP2439',x=4560,y=559)
        via=mt.courtyard_stairs(self.at,f,m)
        self.assertLess(via[0].y,520)
        self.assertGreater(via[-1].x,4584)
        self.assertFalse(mt.courtyard_stairs(self.at,ch.point(4583,550),m))
        projection=dict(x=4577,y=523,id=m.id,radius=11)
        with patch.object(rt,'failed',return_value=[projection]):
            self.assertTrue(mt.courtyard_stairs(self.at,f,m))
            self.assertFalse(mt.approach(self.at,f,m,allow_stairs=False))
            line=mt.approach(self.at,ch.point(4360,515),m)
            self.assertIn(ch.point(4548,514),line)
            self.assertEqual(tuple(rt.xy(p) for p in line[-5:]),mt.STAIRS)
        with patch.object(rt,'failed',return_value=[dict(projection,kind='fight')]):
            self.assertFalse(mt.courtyard_stairs(self.at,f,m))
        with patch.object(rt,'failed',return_value=[dict(x=4574,y=523)]):
            self.assertFalse(mt.courtyard_stairs(self.at,f,m))

    def test_two_independent_pickups_survive_a_third_unverified_visit(self):
        import material_route
        now=time.time()
        row=dict(target='MT1',ticket='a',at=now-8,name='小罐螺',votes=3,quantity=1,
                 phase='入账已核实',verified=True,baseline_clear=True)
        self.assertTrue(mt.remember_receipt(row))
        self.assertFalse(mt.remember_receipt(row))
        self.assertTrue(mt.remember_receipt(dict(row,target='MT2',ticket='b')))
        self.assertFalse(mt.remember_receipt(dict(row,target='MT3',votes=1)))
        self.assertFalse(mt.remember_receipt(dict(row,target='MT4',baseline_clear=False)))
        self.assertFalse(mt.remember_receipt(dict(row,target='MT5',prompt='小罐螺')))
        self.assertEqual(set(material_route.cooling({})),{'MT1','MT2'})
        with patch.object(time,'time',return_value=now+6*3600):
            self.assertFalse(material_route.cooling({}))
        self.assertEqual(len(mt.receipts()),2)

    def test_retry_limit_survives_restart_and_never_interacts(self):
        target=replace(self.at.db['BX0101'],id='MT1',name='小罐螺',item='material',x=120,y=165)
        self.at._materials={'MT1':target}
        c=Mock()
        c.grab.return_value=np.zeros((1080,1920,3),np.uint8)
        prior=dict(mode='material',phase='寻路',target=target.id,ticket='ticket',steps=14,
                   reroutes=1,target_reroutes=1)
        ch.checkpoint(prior)
        corner=ch.point(101,52)
        with patch.object(ch,'position',return_value=self.f),patch.object(mt,'approach',return_value=[corner]), \
                patch.object(ch,'follow',side_effect=ch.Collision(self.f,corner,'wall')) as follow, \
                patch.object(mt,'exploring',return_value=True),patch.object(ui,'read_items',return_value=ui.Items(ui.NONE)):
            self.assertIn('仍受阻',mt.run(c,self.at,target.id,'ticket'))
        self.assertEqual(follow.call_count,2)
        self.assertEqual(mt.saved()['reroutes'],2)
        self.assertFalse(mt.saved()['verified'])
        self.assertFalse(ch.STATE.exists())
        c.tap.assert_not_called()
        c.button.assert_not_called()


class SampleTests(MapCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(st,'REV','local'))
        self.move=np.array([100,100,0,110,100,0,0,.8,20,.4,18,.6,1,0],np.float64)

    def test_movement_and_ambiguity_filters(self):
        self.assertEqual(scene.label(self.move),0)
        for index,value in [(3,102),(3,140),(4,120),(6,1),(6,-1),(7,.24),(8,8),
                            (9,.96),(10,4),(11,float('nan')),(12,0),(13,1)]:
            row=self.move.copy()
            row[index]=value
            self.assertIsNone(scene.label(row))
        self.move[3]=100.1
        self.assertEqual(scene.label(self.move),1)
        self.move[7]=0
        self.assertEqual(scene.label(self.move),1)

    def test_time_limited_sampling_disabled_by_default(self):
        c=Mock()
        f=replace(self.fpoint(),count=19,error=.5)
        self.assertFalse(obs.enabled())
        self.assertIsNone(obs.before(c,f,'W',.6,'前进'))
        c.grab.assert_not_called()
        for value in [-1,61,True,1.5]:
            self.assertRaises(ValueError,obs.start,value)
        obs.start(1)
        self.assertTrue(obs.enabled())
        self.assertIsNone(obs.before(c,f,'W',.6,'短跳'))
        c.grab.assert_not_called()
        with patch.object(obs.time,'time',return_value=time.time()+61):
            self.assertFalse(obs.enabled())

    def fpoint(self):
        return ch.point(100,100)

    def test_center_crop_only_and_atomic_npz(self):
        a=np.zeros((1080,1920,3),np.uint8)
        a[:140]=a[970:]=a[:,:250]=a[:,1700:]=255
        patch16=obs.crop(a)
        self.assertTrue(np.array_equal(patch16,obs.mask(np.zeros_like(patch16))))
        self.assertFalse(patch16[35,65].any())
        self.assertEqual(patch16.shape,(72,128,3))
        f=replace(self.fpoint(),count=19,error=.5)
        obs.start(2)
        obs.finish((patch16,f,'D',.8,time.monotonic()-12),f)
        self.assertFalse(list(obs.folder().glob('step-*')))
        obs.finish((patch16,f,'D',.8,time.monotonic()),replace(f,x=110))
        p,=list(obs.folder().glob('step-*'))
        with np.load(p,allow_pickle=False) as data:
            self.assertEqual(set(data.files),{'scene','move','rev'})
            self.assertEqual(str(data['rev']),'local')
            self.assertEqual(scene.label(data['move']),0)

    def test_held_out_regions_have_a_gap_and_ground_uses_only_prior_pose(self):
        rows=[dict(x=x) for x in (90,100,150,210,250)]
        a,b=scene.split(rows,150,60)
        self.assertEqual((a,b),([rows[0]],rows[3:]))
        img=np.arange(200*200,dtype=np.uint8).reshape(200,200)
        g=scene.ground(img,self.move)
        self.assertEqual(g[22,16],img[100,100])
        self.assertEqual(g[21,16],img[100,101])
        self.move[3:6]=999
        np.testing.assert_array_equal(g,scene.ground(img,self.move))
