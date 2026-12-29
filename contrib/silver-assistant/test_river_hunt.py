"""River circuit control, position and interruption tests with no live input."""
import json,threading
from dataclasses import replace
from unittest.mock import Mock,patch
from test_map_fixture import MapCase
from atlas_store import write_json
from atlas_cv import Fix
from client import Stop
import river_hunt as r
import silver_api as api
import atlas_job

T='a'*32
U='b'*32

def at(x,y):
    return Fix(x,y,0.,1.37,27,.31)

class RiverTests(MapCase):
    def setUp(self):
        super().setUp()
        self.at.db[r.pin.ID]=replace(self.at.db['GT0001'],id=r.pin.ID,item='explore_pin',x=3850,y=453)
        self.c=Mock()
        self.here=at(*r.pin.END)
        self.fighting=False
        self.enemy=None
        self.hit=False
        self.loot={r.hunt.CLAWS[1]:1}
        self.path=[]
        r.runner.profile().touch()
        for obj,name,call in [
            (r.ch,'position',lambda *a,**kw:self.here),(r.ch,'follow',self.walk),
            (r,'exploring',lambda a:not self.fighting),(r.ch,'hud',lambda a:self.fighting),
            (r.pin,'run',self.pin)]:
            self.enterContext(patch.object(obj,name,side_effect=call))
        self.combat=self.enterContext(patch.object(r.hunt,'combat',side_effect=self.fight))
    def walk(self,c,m,f,d,line,**kwargs):
        self.assertEqual(f,self.here)
        self.here=at(m.x,m.y)
        self.path.append((d['phase'],d['index']))
        if d['index']==self.enemy and not self.hit:
            self.hit=True
            self.fighting=True
            raise r.ch.Encounter()
        d['steps']+=1
        return self.here
    def fight(self,c,j):
        self.assertTrue(r.saved()['engaged'])
        self.assertEqual(r.saved()['phase'],'wolf_fight')
        self.fighting=False
        r.hunt.finish(j,self.loot)
    def pin(self,c,atlas,ticket):
        self.assertTrue(r.pin.on_street(self.here))
        write_json(self.world/'图钉恢复.json',dict(ticket=ticket,stage='可用',at=list(r.pin.END),recovered=[]))
    def test_preview(self):
        with patch('silver_api.launch') as launch:
            self.assertEqual(api.process(self.at,'RiverHunt',{},threading.Event(),True,None)['max_encounters'],1)
            with self.assertRaises(PermissionError):
                api.process(self.at,'RiverHunt',{'commit':True},threading.Event(),False,None)
            with self.assertRaises(ValueError):api.prepare(self.at,'RiverHunt',{'count':3})
            launch.assert_not_called()
    def test_east_and_return(self):
        self.enemy=r.SPOTS[0]
        r.run(self.c,self.at,T)
        self.assertEqual(atlas_job.outcome('river','-',T),'结束')
        self.assertEqual(r.saved()['drops'],self.loot)
        self.assertTrue(r.saved()['pin_verified'])
        self.assertNotIn(('go',r.SPOTS[1]),self.path)
        r.run(self.c,self.at,T)
        self.combat.assert_called_once()
        self.c.tap.assert_not_called()
    def test_north_unclear_no_more_fights(self):
        self.enemy=r.SPOTS[1]
        self.loot={}
        r.run(self.c,self.at,T)
        self.assertIn(('go',r.SPOTS[0]),self.path)
        self.assertEqual(r.status(T),'待核验')
        self.combat.assert_called_once()
        self.assertTrue(r.saved()['pin_verified'])
    def test_absent(self):
        r.run(self.c,self.at,T)
        self.assertEqual(r.status(T),'目标未达')
        self.assertEqual(r.saved()['result'],'absent')
        self.combat.assert_not_called()
    def test_no_attack_at_unrelated_location(self):
        self.enemy=3
        with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.combat.assert_not_called()
        self.assertFalse(r.saved()['engaged'])
    def test_interrupt_after_reserving(self):
        self.enemy=r.SPOTS[0]
        self.combat.side_effect=Stop('F9')
        with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.assertEqual(r.status(T),'待核验')
        with self.assertRaises(Stop):r.run(self.c,self.at,U)
        self.fighting=False
        r.run(self.c,self.at,U)
        self.assertEqual(r.saved()['ticket'],T)
        self.assertEqual(r.status(U),'待核验')
        self.combat.assert_called_once()
    def test_resume_road(self):
        real=self.walk
        def pause(c,m,f,d,*args,**kw):
            if d['index']==8:raise Stop('F9')
            return real(c,m,f,d,*args,**kw)
        with patch.object(r.ch,'follow',side_effect=pause):
            with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.assertEqual(r.saved()['index'],8)
        r.run(self.c,self.at,U)
        self.assertEqual(self.path.count(('go',2)),1)
        self.assertEqual(r.saved()['ticket'],T)
        self.assertEqual(r.saved()['launch'],U)
    def test_reject_wrong_map_and_jump(self):
        self.here=at(380,110)
        with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.at.db.clear()
        with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.assertFalse(self.path)

    def test_sparse_shore_uses_second_scale(self):
        low=replace(at(3621,421),count=11)
        hi=at(3621.3,420.7)
        with patch('ash_flow.near_map') as area,patch('ash_flow.locator') as base,patch.object(r.ch,'exploring',return_value=True):
            base.return_value.stable.return_value=low
            loc=area.return_value
            loc.stable.return_value=hi
            self.assertEqual(r.ch.river_fix(self.c,low),hi)
            area.assert_called_once_with(3600,480)
            for bad in [at(3621,426),replace(hi,count=10),replace(hi,angle=13),
                        replace(hi,error=2.1),replace(hi,scale=1.32)]:
                loc.stable.return_value=bad
                with self.assertRaises(Stop):r.ch.river_fix(self.c,low)
            loc.stable.side_effect=[at(3621,426),hi]
            self.assertEqual(r.ch.river_fix(self.c,low),hi)
            base.return_value.stable.return_value=at(3621,431)
            loc.stable.side_effect=[at(3621,431)]
            with self.assertRaises(Stop):r.ch.river_fix(self.c,low)
            self.c.walk.assert_not_called()

    def test_verify_existing_capture_before_returning(self):
        i=r.SPOTS[0]
        self.here=at(*r.ROUTE[i])
        old=r.Circuit(T)
        proof={'count':100,'sha256':'d'*64}
        old.move('receipt','原场核验',engaged=True,index=i,last=list(r.ROUTE[i]),evidence=proof)
        with patch.object(r.hunt,'review',return_value=(self.loot,100)) as read:
            r.run(self.c,self.at,U)
            read.assert_called_once_with(T,proof)
        self.combat.assert_not_called()
        self.assertEqual(r.status(U),'结束')
        self.assertTrue(all(k=='home' for k,i in self.path))
        with patch.object(r.hunt,'review',return_value=(self.loot,100)) as read:
            res=api.process(self.at,'HuntProof',dict(ticket=T),threading.Event(),False,None)
            self.assertTrue(res['linked'])
            read.assert_called_once_with(T,proof)

    def test_arrival_route_never_enters_second_fight(self):
        self.enemy=r.SPOTS[0]
        def return_stop(c,m,f,d,*args,**kw):
            if d['phase']=='home':
                self.fighting=True
                raise r.ch.Encounter('返程遇敌')
            return self.walk(c,m,f,d,*args,**kw)
        with patch.object(r.ch,'follow',side_effect=return_stop):
            with self.assertRaises(r.ch.Encounter):r.run(self.c,self.at,T)
        self.assertEqual(r.saved()['phase'],'home')
        self.assertEqual(r.saved()['drops'],self.loot)
        self.assertNotEqual(r.status(T),'结束')
        self.fighting=False
        r.run(self.c,self.at,U)
        self.combat.assert_called_once()
        self.assertEqual(r.status(U),'结束')

    def test_poll_race_keeps_worker_handle(self):
        h=Mock()
        with patch.object(api,'launch',return_value=(T,h)) as start, \
             patch.object(api.win32event,'WaitForSingleObject',side_effect=[api.win32event.WAIT_TIMEOUT,0]), \
             patch.object(api,'get_json',side_effect=[PermissionError(),dict(stage='目标未达',ticket=T)]):
            data=api.process(self.at,'RiverHunt',dict(commit=True),threading.Event(),True,Mock())
            self.assertFalse(data['goal_met'])
            start.assert_called_once()
            h.Close.assert_called_once()

    def test_preserve_evidence_and_block_reusing_old_ids(self):
        i=r.SPOTS[0]
        self.here=at(*r.ROUTE[i])
        proof=dict(count=43,sha256='d'*64)
        r.Circuit(T).move('receipt','原场核验',engaged=True,index=i,last=list(r.ROUTE[i]),evidence=proof)
        with patch.object(r.hunt,'review',return_value=(self.loot,43)):
            r.run(self.c,self.at,U)
        paths=len(self.path)
        r.run(self.c,self.at,T)
        self.assertEqual(paths,len(self.path))
        r.run(self.c,self.at,'c'*32)
        self.assertEqual(r.proof(T),proof)
        with patch.object(r.hunt,'review',return_value=(self.loot,43)) as verify:
            data=api.process(self.at,'HuntProof',dict(ticket=T),threading.Event(),False,None)
            verify.assert_called_once_with(T,proof)
            self.assertTrue(data['linked'])
        for ticket in (T,U):
            with self.assertRaises(Stop):r.run(self.c,self.at,ticket)
        self.combat.assert_not_called()

    def test_bad_phase_and_partial_receipt_stop(self):
        j=r.Circuit(T)
        j.move('oops','损坏的阶段')
        with self.assertRaises(Stop):r.run(self.c,self.at,U)
        j.move('receipt','等待核验',engaged=True,evidence=dict(count=65,sha256='1'*64))
        with patch.object(r.hunt,'review',return_value=({},0)):
            with self.assertRaises(Stop):r.run(self.c,self.at,U)
        self.assertEqual(r.status(U),'待核验')
        self.assertFalse(self.path)
        self.combat.assert_not_called()

    def test_bench_redirect_only_on_known_bend(self):
        self.here=at(3644,228)
        old=r.Circuit(T)
        old.move('go','长椅',index=14,last=[3644,228],leg=[3650,228],trail=[[3644,229],[3644,228],[3644,228]])
        self.assertTrue(r.bench_lane(old.data,self.here))
        self.assertFalse(r.bench_lane(dict(old.data,index=13),self.here))
        self.assertFalse(r.bench_lane(dict(old.data,trail=[[3644,229]]),self.here))
        r.run(self.c,self.at,U)
        self.assertEqual(r.saved()['reroutes'],1)
        self.assertEqual(r.saved()['bench_done'],'go')
        self.assertEqual(r.saved()['phase'],'done')
        self.assertTrue(r.saved()['pin_verified'])
        self.combat.assert_not_called()

    def test_bench_detour_not_repeated_or_used_elsewhere(self):
        trial=r.Circuit(T)
        self.here=at(3644,228)
        trial.move('go','长椅',index=14,last=[3644,228],bench_from=3644,bench_done='go')
        with self.assertRaises(Stop):r.run(self.c,self.at,U)
        trial.move('go','长椅',index=13,bench_done=None)
        with self.assertRaises(Stop):r.run(self.c,self.at,U)
        self.assertFalse(self.path)

    def test_receipt_stays_pending_without_matching_return(self):
        self.enemy=r.SPOTS[1]
        with patch.object(r.pin,'run',return_value=None):
            write_json(self.world/'图钉恢复.json',dict(ticket=U,stage='可用'))
            with self.assertRaises(Stop):r.run(self.c,self.at,T)
        self.assertEqual(r.saved()['phase'],'pin')
        self.assertEqual(r.status(T),'目标未达')
        r.run(self.c,self.at,U)
        self.assertEqual(r.status(U),'结束')
        self.combat.assert_called_once()

    def test_past_corner_on_next_street(self):
        corner=at(3620,421)
        here=at(3628.84,421.64)
        next_street=(3640,429)
        self.assertTrue(r.ch.passed_corner(here,corner,next_street))
        for f in (at(3629,414),at(3615,419),at(3639,428),replace(here,count=17),replace(here,error=.86)):
            self.assertFalse(r.ch.passed_corner(f,corner,next_street))
        self.assertFalse(r.ch.passed_corner(here,corner,None))
        self.assertFalse(r.ch.passed_corner(here,corner,(3620,421)))
        self.here=here
        j=r.Circuit(T)
        j.move('home','返程',index=7,last=[here.x,here.y],result='absent')
        dest=r.hunt.ash.world_point(3620,421)
        r.segment(self.c,j,here,dest,False)
        self.assertEqual(r.ch.follow.call_args.kwargs['next_street'],next_street)
        j.move('go','接近',index=r.SPOTS[0])
        r.segment(self.c,j,self.here,dest,True)
        self.assertIsNone(r.ch.follow.call_args.kwargs['next_street'])

    def test_intersection_wait_then_continue_once(self):
        j=r.Circuit(T)
        self.here=at(3625,407)
        j.move('home','返程',index=7,last=[3625,407],result='absent')
        q=r.hunt.ash.world_point(*r.STREET[7])
        with patch.object(r.ch,'follow',side_effect=[r.ch.Blocked('街口受阻'),at(3620,421)]) as go:
            f=r.segment(self.c,j,self.here,q,False)
            self.assertEqual(f,at(3620,421))
            self.assertEqual(go.call_count,2)
            self.assertEqual(go.call_args.kwargs['next_street'],r.STREET[6])
        self.c.hold.assert_called_once_with(2.6)
        with self.assertRaises(Stop):r.wait_on_street(self.c,r.Circuit(U),q)
        self.c.hold.assert_called_once()

    def test_wait_cancel_and_drift(self):
        q=r.hunt.ash.world_point(*r.STREET[7])
        j=r.Circuit(T)
        for reason in ('F9','移动'):
            j.move('home','返程',index=7,last=[3625,407],result='absent',waited=[])
            self.c.hold.side_effect=Stop('F9') if reason=='F9' else None
            with patch.object(r.ch,'position',side_effect=[at(3625,407),at(3630,414)]), \
                 patch.object(r.ch,'follow',side_effect=r.ch.Blocked('路口受阻')) as move:
                with self.assertRaises(Stop):r.segment(self.c,j,at(3625,407),q,False)
                move.assert_called_once()
                self.assertEqual(r.saved()['waited'],[['home',7]])
        self.combat.assert_not_called()
