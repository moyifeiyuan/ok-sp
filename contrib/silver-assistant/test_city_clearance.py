"""Static street clearance tests use synthetic layers and map data."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import numpy as np
from atlas_cv import Fix
import city_routes as city
import city_entry as ce
import city_pilot as pilot
import city_travel as travel
from client import Stop


class TestClearance(TestCase):
    def setUp(self):
        self.wall=dict(x=20.,y=0.,radius=2.,bottom=80.,top=195.)

    def test_shallow_contact_permits_only_exit(self):
        from city_clearance import Field
        planes=np.array([[1.,0,0,-2],[-1,0,0,-2],[0,1,0,-2],[0,-1,0,-2]])
        field=Field(np.array([[-1.,-1,50,1,1,120]]),np.array([0,4]),planes)
        q=np.array([[1.,1.,0,0],[2.,1.,0,0]])
        here=np.array([1.9,0.])
        self.assertTrue(field.outward([0],here,[5,0],q))
        for end in ([-5,0],[1.9,4],[2.2,4]):
            self.assertFalse(field.outward([0],here,end,q))
        self.assertFalse(field.outward([0],np.array([1.5,0.]),[5,0],q))
        q[1,3]=4
        self.assertFalse(field.outward([0],here,[5,0],q))

    def test_lower_level_only(self):
        vs=np.array([[0,0,100],[40,0,100],[20,9,100],[0,0,500],[40,0,500]])
        edges=np.array([[0,1,0],[0,2,0],[2,1,0],[3,4,0]])
        street=city.Streets(vs,edges,np.arange(5),fixtures=(self.wall,))
        self.assertEqual(street.fixed_ban,{0})
        with patch('city_routes.panels',return_value=[]):
            lower,_=street.find((0,0),{1:0},[],height=100)
            upper,_=street.find((0,0),{4:0},[],height=500)
        self.assertIn([20.,9.,100.,0],lower)
        self.assertEqual(upper[-1],[40.,0.,500.,0])
        self.assertEqual(len(upper),3)

    def test_body_height_and_slopes(self):
        w=dict(self.wall,bottom=303.,top=400.)
        self.assertFalse(city.blocked([0,0,100],[40,0,100],[w]))
        self.assertTrue(city.blocked([0,0,100],[40,0,140],[w]))
        self.assertTrue(city.blocked([0,0],[40,0],[w]))
        self.assertTrue(city.blocked([0,0,500],[40,0,500],[dict(x=20,y=0,radius=1)]))

    def test_slow_down_only_near_same_level(self):
        with patch('city_routes.obstacles',return_value=(self.wall,)):
            lower=pilot.Track([[0.,4.,100,0],[50.,4.,100,0]])
            upper=pilot.Track([[0.,4.,500,0],[50.,4.,500,0]])
        f=Fix(0.,4.,90.,1.37,20,.25)
        self.assertLessEqual(lower.step(f,[],None,16)[1],.18)
        self.assertGreater(upper.step(f,[],None,16)[1],.18)

    def test_bad_obstacle_data(self):
        with TemporaryDirectory() as tmp,patch.object(city.st,'BASE',Path(tmp)):
            p=Path(tmp)/city.OBSTACLES
            self.assertFalse(city.obstacles())
            for r,valid in ((2.,True),(-1.,False),(np.nan,False)):
                np.savez_compressed(p,rev=city.st.REV,network=city.DIGEST,obs=[[1,2,r,20,50]])
                with patch.object(city,'OBSTACLE_HASH',sha256(p.read_bytes()).hexdigest()):
                    self.assertEqual(bool(city.obstacles()),valid)
                self.assertFalse(city.obstacles())

    def test_roof_requires_both_sources(self):
        line=[[0,0,100,0],[1,0,100,0]]
        known={(0,0,100,1,0,100):[0,1,0,0,0,0]}
        with patch('city_entry.surfaces',return_value=known) as data,patch('city_routes.obstacles',return_value=()) as fixtures:
            with self.assertRaisesRegex(Stop,'街道障碍'):ce.classify(line,kind='hook2228')
            fixtures.return_value=(self.wall,)
            ground,slow=ce.classify(line,apply=True,kind='hook2228')
            self.assertEqual((ground['bounds_only'],slow,line[1][3]),(1,1,3))
            data.return_value={}
            with self.assertRaisesRegex(Stop,'路面资料'):ce.classify(line,kind='hook2228')

    def test_gate_checkpoint_bound_to_surface(self):
        from unittest.mock import Mock
        m=Mock(id='SP2054')
        at=Mock(db={'SP2054':m})
        def signature():
            j=ce.Journey(at,'hook2228',{},'same')
            return travel.signature(m,j.data)
        before=signature()
        with patch.object(ce,'ROOF_HASH','other'):
            self.assertNotEqual(before,signature())
        with patch.object(ce,'GROUND_HASH','other'):
            self.assertEqual(before,signature())


class TestStride(TestCase):
    def field(self,x):
        from city_clearance import Field
        # One already-expanded axis-aligned hull in map units.
        return Field(np.array([[x,-1,100,x+1,1,240.]]),np.array([0,6]),
                     np.array([[1,0,0,-x-1],[-1,0,0,x],[0,1,0,-1],[0,-1,0,-1],
                               [0,0,1,-200],[0,0,-1,-68]],float))

    def test_crossing_with_free_endpoints(self):
        f=self.field(8)
        ids=f.near(0,0,100,100,17)
        self.assertEqual(len(ids),1)
        self.assertFalse(f.clear(ids,(0,0),(14,0),100,100))
        self.assertFalse(f.clear(ids,(14,0),(0,0),100,100))
        self.assertTrue(f.clear(ids,(0,0),(7.9,0),100,100))
        self.assertTrue(f.clear(ids,(0,1.1),(14,1.1),100,100))
        self.assertFalse(f.clear(ids,(0,1),(14,1),100,100))

    def test_distinct_floors(self):
        f=self.field(2)
        self.assertFalse(len(f.near(0,0,320,320,10)))
        self.assertTrue(f.clear([0],(0,0),(6,0),210,310))
        self.assertFalse(f.clear([0],(0,0),(6,0),198,310))

    def test_fast_and_slow_step_must_clear_geometry(self):
        f=Fix(0.,0.,90.,1.37,20,.25)
        for x in (3.,9.):
            track=pilot.Track([[0.,0.,100.,0],[50.,0.,100.,0]])
            track.clearance=self.field(x)
            key,sec,*_=track.step(f,[],None,16.)
            self.assertTrue(key!='W' or sec*21+.40<x)
        self.assertGreater(sec,.18)

    def test_required_file_and_hash(self):
        from city_clearance import FILE, load
        with TemporaryDirectory() as tmp,patch.object(city.st,'BASE',Path(tmp)):
            with self.assertRaises(Stop):load()
            (Path(tmp)/FILE).write_bytes(b'wrong')
            with self.assertRaises(Stop):load()

    def test_bad_geometry(self):
        from city_clearance import Field
        for offset in (np.array([0,5]),np.array([0,6],float)):
            with self.assertRaises(Stop):Field(np.zeros((1,6)),offset,np.zeros((6,4)))


class TestStreetIndex(TestCase):
    def test_index_against_full_scan(self):
        from city_clearance import Field
        rng=np.random.default_rng(135)
        a=rng.uniform(-240,200,(5100,3))
        b=a+[8.,5.,20.]
        a[0]=[-300.,-300.,0.]
        b[0]=[300.,300.,300.]
        a[1]=[56.,0.,0.]
        b[1]=[58.,1.,90.]
        field=Field(np.column_stack((a,b)),np.arange(5101)*4,np.zeros((5100*4,4)))
        self.assertIsNotNone(field.tiles)
        self.assertIn(0,field.large)
        self.assertIn(1,field.near(32.,0.,0.,10.,24.))
        for x in (-64.,-32.01,-32.,0.,32.,64.,65.):
            for y in (-32.,-.001,32.,48.):
                for span in (0.,6.,22.,24.,24.01):
                    expect=np.flatnonzero((a[:,0]<=x+span)&(b[:,0]>=x-span)&(a[:,1]<=y+span)
                                          &(b[:,1]>=y-span)&(b[:,2]>=40)&(a[:,2]<=178))
                    np.testing.assert_array_equal(np.sort(field.near(x,y,0,10,span)),expect)

    def test_ramp_top_does_not_block_torso_above_it(self):
        from city_clearance import Field
        p=np.array([[1.,0.,0.,-5.],[-1.,0.,0.,3.],[0.,1.,0.,-1.],[0.,-1.,0.,-1.]])
        q=np.array([[0.,0.,50],[5.,0.,150.]])
        def model(top):
            return Field(np.array([[3.,-1.,40.,5.,1.,top]]),np.array([0,4]),p)
        f=model(115.)
        self.assertFalse(f.clear([0],(0,0),(5,0),50,150))
        self.assertTrue(f.allows([0],(0,0),(5,0),q))
        self.assertTrue(f.allows([0],(5,0),(0,0),q[::-1]))
        self.assertFalse(model(225.).allows([0],(0,0),(5,0),q))
        self.assertFalse(f.allows([0],(0,0),(5,0),np.array([[0.,0.,50],[5.,0.,450.]])))

    def test_vertical_and_horizontal_overlap_must_coincide(self):
        from city_clearance import Field
        planes=np.array([[1.,0.,0.,-5.],[-1.,0.,0.,4.],[0.,1.,0.,-1.],[0.,-1.,0.,-1.]])
        f=Field(np.array([[4.,-1.,40.,5.,1.,140.]]),np.array([0,4]),planes)
        self.assertTrue(f.clear([0],(0,0),(5,0),50,150,linear=True))
        self.assertTrue(f.clear([0],(5,0),(0,0),150,50,linear=True))
        self.assertFalse(f.clear([0],(0,0),(5,0),50,105,linear=True))

    def test_changed_geometry_rejects_saved_route(self):
        import city_clearance as c
        from unittest.mock import Mock
        target=Mock(id='T')
        with patch.object(c,'installed',return_value=False):
            old=travel.signature(target,dict(instance='same'))
        with patch.object(c,'installed',return_value=True),patch.object(c,'FULL_HASH','abc'):
            current=travel.signature(target,dict(instance='same'))
            self.assertNotEqual(old,current)
            with patch.object(c,'FULL_HASH','def'):
                self.assertNotEqual(current,travel.signature(target,dict(instance='same')))

    def test_bad_network_file_cannot_downgrade(self):
        import city_clearance as c
        with TemporaryDirectory() as tmp,patch.object(city.st,'BASE',Path(tmp)):
            self.assertFalse(c.installed())
            (Path(tmp)/c.FULL_FILE).write_bytes(b'invalid')
            self.assertTrue(c.installed())
            with self.assertRaises(Stop):c.load(full=True)


    def test_missing_and_mismatched_link_files(self):
        import city_clearance as c
        with TemporaryDirectory() as tmp,patch.object(city.st,'BASE',Path(tmp)):
            full=Path(tmp)/c.FULL_FILE
            link=Path(tmp)/c.LINK_FILE
            full.touch()
            with self.assertRaises(Stop):c.links()
            for ids,shapes,ok in (([0,3],c.FULL_HASH,True),([1,1],c.FULL_HASH,False),([2],'bad',False)):
                np.savez_compressed(link,network=city.DIGEST,shapes=shapes,idx=np.array(ids,dtype=np.int32))
                with patch.object(c,'LINK_HASH',sha256(link.read_bytes()).hexdigest()):
                    if ok:self.assertEqual(c.links(),frozenset(ids))
                    else:
                        with self.assertRaises(Stop):c.links()
            full.unlink()
            with self.assertRaises(Stop):c.installed()

    def test_blocked_link_cannot_be_reused_in_reverse(self):
        vs=np.array([[0,0,100],[10,0,100],[20,0,100],[10,8,100]])
        edges=np.array([[0,1,0],[1,2,0],[0,3,0],[3,2,0]])
        with self.assertRaises(Stop):city.Streets(vs,edges,np.arange(4),solid={4})
        street=city.Streets(vs,edges,np.arange(4),solid={1})
        with patch('city_routes.panels',return_value=[]):
            for x,target in ((0,2),(20,0)):
                line,_=street.find((x,0),{target:0},[])
                self.assertIn([10.,8.,100.,0],line)
