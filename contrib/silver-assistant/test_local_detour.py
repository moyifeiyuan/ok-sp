import unittest
from unittest.mock import patch
from atlas_cv import Fix
from local_detour import LocalDetour,STEP,direction,KEYS

def pose(x=0,y=0,angle=0):
    return Fix(x,y,angle,1.37,30,.25)

def go(p,k):
    vx,vy=direction(p.angle,k)
    return pose(round(p.x+vx*STEP/(max(abs(vx),abs(vy))),6),
                round(p.y+vy*STEP/(max(abs(vx),abs(vy))),6),p.angle)

class DetourTests(unittest.TestCase):
    def test_soft_warning_keeps_a_unique_pass_and_respects_the_camera(self):
        clock=[5.]
        nav=LocalDetour(lambda:clock[0])
        nav.observe(pose(),pose(),'D')
        p=pose(0,7,angle=90)
        target=pose(30,13)
        self.assertEqual(nav.cautions(p),((1.,0.),))
        self.assertEqual(nav.choose(p,target,lambda a,b:True),'W')
        self.assertNotIn(nav.choose(p,target,lambda a,b:True,preview_caution=True),('W','WA','WD'))
        self.assertEqual(nav.choose(p,pose(30,7),lambda a,b:abs(b[1]-7)<.01,preview_caution=True),'W')
        self.assertEqual(nav.choose(p,target,lambda a,b:True),'W')
        clock[0]=15.
        self.assertFalse(nav.cautions(p))
        self.assertEqual(nav.choose(p,target,lambda a,b:True,preview_caution=True),'W')

    def test_warning_expires_on_motion_recovery_jump_and_resume(self):
        nav=LocalDetour()
        p=pose()
        nav.observe(p,p,'D')
        state=nav.snapshot(p,pose(35,0),1.)
        self.assertTrue(nav.restore(state,p,pose(35,0),1.5))
        self.assertFalse(nav.cautions(p))
        nav.observe(p,p,'D')
        self.assertFalse(nav.cautions(pose(12,0)))
        nav.observe(p,pose(4,0),'D')
        self.assertFalse(nav.cautions(p))
        nav.observe(p,p,'D')
        for i in range(3):nav.observe(p,pose(0,3),'S')
        self.assertFalse(nav.cautions(p))
        nav.observe(p,p,'D')
        nav.observe(p,pose(60,0),'D')
        self.assertFalse(nav.cautions(p))

    def test_u_requires_first_moving_away(self):
        p=pose()
        goal=pose(18,0)
        def clear(a,b):
            x,y=(round(t/STEP) for t in b)
            return not ((-2<=x<=1 and abs(y)==1) or (x==1 and y==0))
        nav=LocalDetour()
        nav.observe(p,p,'D')
        self.assertEqual(nav.choose(p,goal,clear),'A')
        trail=[]
        for _ in range(16):
            if p.distance(goal)<4:break
            k=nav.choose(p,goal,clear)
            self.assertIn(k,KEYS)
            nxt=go(p,k)
            self.assertTrue(clear((p.x,p.y),(nxt.x,nxt.y)))
            nav.observe(p,nxt,k)
            p=nxt
            trail.append((p.x,p.y))
        self.assertLess(p.distance(goal),4,trail)

    def test_narrow_dogleg_and_no_corner_cut(self):
        p=pose()
        nav=LocalDetour()
        nav.observe(p,p,'D')
        allowed={(0,6),(0,12),(6,12),(12,12),(18,12),(18,6),(18,0)}
        def clear(a,b):return tuple(map(round,b)) in allowed
        self.assertEqual(nav.choose(p,pose(18,0),clear),'S')
        allowed.remove((0,6))
        self.assertEqual(nav.choose(p,pose(18,0),clear),'')

    def test_heading_rotation_ttl_and_loss_of_pose(self):
        now=[0.]
        p=pose()
        nav=LocalDetour(lambda:now[0])
        nav.observe(p,p,'D')
        everything=lambda a,b:True
        self.assertNotIn(nav.choose(pose(angle=90),pose(36,0),everything),('W','WA','WD'))
        now[0]=23
        self.assertIsNone(nav.choose(p,pose(36,0),everything))
        nav.observe(p,p,'D')
        nav.observe(p,pose(100,0),'D')
        self.assertIsNone(nav.choose(p,pose(36,0),everything))

    def test_success_forgets_only_traversed_direction(self):
        p=pose()
        nav=LocalDetour()
        for k in ('D','A'):nav.observe(p,p,k)
        nav.observe(p,pose(5,0),'D')
        self.assertEqual(len(nav.hits),1)
        self.assertLess(nav.hits[0][1][0],0)

    def test_shared_follow_drives_planner_for_different_tasks(self):
        import chest_run as ch
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        p=pose(140,140)
        goal=NS(x=176,y=140,id='sample',item='chest_white',walkable=True)
        for mode in ('hunt','material','walk','chest'):
            client=Mock()
            report=dict(mode=mode,steps=0,jump_unavailable=True)
            with (patch.object(ch,'position',side_effect=[p,p,pose(140,146),pose(176,140)]),
                  patch.object(ch,'checkpoint'),patch.object(ch,'log_step'),
                  patch.object(ch.paths,'failed',return_value=[]),patch('field_runner.ready',return_value=False),
                  patch('nav_observe.before',return_value=None)):
                self.assertLess(ch.follow(client,goal,p,report,[goal]).distance(goal),1)
                self.assertTrue(any('实际位移' in a.args[0] for a in client.log.call_args_list))
                client.tap.assert_not_called()


    def test_wall_slide_persists_across_verified_restart(self):
        import json
        alive=lambda a,b:True
        for rotation in (0,90,180,270):
            from math import radians,cos,sin
            r=radians(rotation)
            def turn(x,y,angle):
                return pose(x*cos(r)-y*sin(r),x*sin(r)+y*cos(r),angle+rotation)
            goal=turn(-51,2,0)
            nav=LocalDetour()
            a=turn(.25,-2.49,-67.68)
            b=turn(0,0,-67.66)
            c=turn(-.02,1.09,-67.97)
            nav.observe(a,b,'WA')
            self.assertIsNotNone(nav.wall)
            nav.observe(b,c,'A')
            d=turn(.25,-7.68,-64.52)
            nav.observe(c,d,'WD')
            blob=json.loads(json.dumps(nav.snapshot(d,goal,10)))
            after=LocalDetour()
            self.assertTrue(after.restore(blob,d,goal,65))
            k=after.choose(d,goal,alive)
            vec=direction(d.angle,k)
            self.assertGreater(sum(x*y for x,y in zip(vec,after.wall[2])),.25)
            after.observe(d,turn(-5,-9,-65),'W')
            self.assertIsNone(after.wall)
            for loc,target,t in ((d,a,65),(a,goal,65),(d,goal,400),(d,goal,0)):
                self.assertFalse(LocalDetour().restore(blob,loc,target,t))

    def test_long_loop_discourages_same_exit_even_after_relaunch(self):
        import json
        p=pose()
        goal=pose(40,0)
        nav=LocalDetour()
        for k in 'DDSSAAWW':
            q=go(p,k)
            nav.observe(p,q,k)
            p=q
        self.assertTrue(nav.loop_exits(p))
        self.assertFalse(nav.hits)
        resume=LocalDetour()
        self.assertTrue(resume.restore(json.loads(json.dumps(nav.snapshot(p,goal,100))),p,goal,110))
        self.assertIn(resume.choose(p,goal,lambda a,b:True),('W','A','S','WA','SA'))
        self.assertEqual(resume.choose(p,goal,lambda a,b:b[0]>a[0] and abs(b[1])<.1),'D')
        self.assertEqual(resume.choose(p,goal,lambda a,b:False),'')

    def test_short_slide_and_expired_return_are_not_loops(self):
        now=[0.]
        nav=LocalDetour(lambda:now[0])
        p=pose()
        for k in 'DSAW':
            q=go(p,k)
            nav.observe(p,q,k)
            p=q
        self.assertFalse(nav.loop_exits(p))
        for k in 'DDSSAAWW':
            q=go(p,k)
            nav.observe(p,q,k)
            p=q
        self.assertTrue(nav.loop_exits(p))
        now[0]=91.
        self.assertFalse(nav.loop_exits(p))
        self.assertIsNone(nav.choose(p,pose(40,0),lambda a,b:True))

    def test_recorded_return_changes_world_heading(self):
        # Relative positions only. Coordinate origin and camera orientation are arbitrary.
        nav=LocalDetour()
        seq=[pose(x,y,angle) for x,y,angle in [
            (0,0,-71),(-2,5,-71),(-3.5,10,-71),(2,10,-71),(7,11,-71),
            (6,11,-71),(8,11,-71),(9,5,-69),(7,6,-70),(2,8,-71),
            (3,3,-69),(-2,5,-71)]]
        for a,b in zip(seq,seq[1:]):nav.observe(a,b,a.direction(b))
        self.assertTrue(nav.loop_exits(seq[-1]))
        self.assertFalse(nav.loop_exits(pose(30,10)))
        nav.observe(seq[-1],pose(100,100),'W')
        self.assertFalse(nav.loop_exits(seq[-1]))
