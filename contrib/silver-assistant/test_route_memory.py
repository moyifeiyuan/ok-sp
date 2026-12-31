import tempfile
import time
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch,Mock
import route_memory as mem
import chest_run as cr
from atlas_cv import Fix
from ash_flow import world_point

def at(x,y,n=32):
    return Fix(x,y,0,1.37,n,.27)

class LearnedRoutes(TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(cr,'DATA',self.folder))
        self.path=self.folder/'成功绕行.json'
        self.end=[3463,541]
        self.m=world_point(*self.end)
        self.trail=[[3470,567],[3465,571],[3463,573],[3456,566],[3444,562],[3441,558],[3451,551],[3460,547],[3462,544]]
        self.f=at(3471,572)
    def test_real_choke_point_turns_remain_in_order(self):
        self.assertTrue(mem.store(self.path,self.trail,self.end))
        hint,line=cr.remembered(self.f,self.m,{'mode':'hunt'},[])
        self.assertIsNotNone(hint)
        self.assertEqual(line[-1],self.m)
        self.assertLessEqual(min(q.x for q in line),3444)
        self.assertEqual(cr.remembered(self.f,self.m,{'mode':'hunt'},[dict(x=3441,y=558)]),(None,[]))
        for f,mode in [(self.f,'puzzle'),(self.f,None),(at(3471,572,12),'hunt'),(at(3498,580),'hunt')]:
            self.assertEqual(cr.remembered(f,self.m,{'mode':mode},[]),(None,[]))
        self.assertIsNone(mem.find(self.path,self.end,self.trail[0]))
        self.assertIsNone(mem.find(self.path,self.trail[0],[3463,542]))
    def test_bad_expired_and_large_hops(self):
        now=time.time()
        for bad in [None,[],1,'a',dict(stamp=now,via=self.trail,to=[1,float('nan')]),
                    dict(stamp=now-mem.MAX_AGE,via=self.trail,to=self.end),
                    dict(stamp=now,via=self.trail+[[0,0]],to=self.end)]:
            self.assertFalse(mem.valid(bad,now))
        self.path.write_text('{','utf8')
        self.assertEqual(mem.load(self.path),[])
        self.assertFalse(mem.store(self.path,self.trail[:2],self.end))
        self.assertFalse(mem.store(self.path,self.trail*9,self.end))
    def test_learn_only_after_reroute(self):
        def through(c,m,f,r,line,*,record):
            record.extend([at(x,y) for x,y in self.trail[1:]])
            return record[-1]
        with patch.object(cr.paths,'failed',return_value=[]),patch.object(cr,'itinerary',return_value=[self.m]),patch.object(cr,'follow',side_effect=through):
            cr.travel(Mock(),self.m,at(*self.trail[0]),{'mode':'hunt','target_reroutes':1})
        self.assertTrue(mem.load(self.path))
        with patch.object(cr.paths,'failed',return_value=[]),patch.object(cr,'follow',side_effect=cr.Collision(self.f,self.m,'墙')),patch.object(cr.paths,'remember_wall',return_value=[]),patch.object(cr,'planned',return_value=[self.m]):
            report={'mode':'hunt'}
            with self.assertRaises(cr.Blocked):cr.travel(Mock(),self.m,self.f,report)
        self.assertEqual(report['learned_routes'],1)
        self.assertEqual(report['reroutes'],2)
        self.assertFalse(mem.load(self.path))
