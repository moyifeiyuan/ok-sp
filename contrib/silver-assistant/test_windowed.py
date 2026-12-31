"""Checks for client-only WGC crops and decorated Win32 placements."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import os,threading
from client import gui,api,con,rect,Stop,np
from bg_capture import WindowFrames,borders,crop_offsets,window_box
from bg_pointer import client_point,at_box,move_only,restore,shifted_box
from menu_shield import align
import menu_shield

class FrameTests(TestCase):
    def setUp(self):
        f=self.f=object.__new__(WindowFrames)
        f.lock=threading.Lock()
        f.ready=threading.Event()
        f.size=(96,54)
        f.crops=crop_offsets((10,40,106,94),(1,6,115,103),(9,6,107,95))
        f.frame_size=f.stamp=f.image=None
        f.problem=''
        f.serial=0
        f.subscribe(Mock())
        self.control=Mock()
    def send(self,w,h,x=0,y=0,t=1):
        b=np.zeros((h,w,4),np.uint8)
        b[y:y+54,x:x+96]=129
        self.f.receive(SimpleNamespace(width=w,height=h,timespan=t,frame_buffer=b),self.control)
    def check_pixels(self):
        f=self.f
        self.assertEqual(f.serial,1)
        self.assertEqual(f.image.shape,(54,96,4))
        self.assertTrue((f.image==129).all())
        self.assertTrue(np.array_equal(f._sampler.call_args.args[0],f.image))
        self.control.stop.assert_not_called()
    def test_visible_bounds(self):
        self.send(98,89,1,34)
        self.check_pixels()
    def test_outer_bounds_and_old_frame(self):
        self.send(114,97,9,34)
        self.send(114,97)
        self.check_pixels()
    def test_client_then_resize(self):
        self.send(96,54)
        self.check_pixels()
        self.send(98,89,1,34,t=2)
        self.control.stop.assert_called_once()
        self.assertEqual(self.f.serial,1)
        self.assertIn('尺寸变化',self.f.problem)
    def test_disagreeing_offsets_and_unknown_size(self):
        self.assertIsNone(crop_offsets((0,0,96,54),(-1,-3,97,55),(0,-4,98,54))[(98,58)])
        self.send(98,87)
        self.control.stop.assert_called_once()
        self.assertIsNone(self.f.image)
        self.f._sampler.assert_not_called()
    def test_edge_outside_client(self):
        self.assertRaises(Stop,client_point,(1919,1079),(960,540))

class CroppedTabTests(TestCase):
    def test_tab_icon_merge_requires_exact_label(self):
        from tab_check import labels,TRAIN
        from test_tab_check import scene
        from vision import Word,Page
        a,p=scene(TRAIN)
        p=Page([w for w in p.items if w.x!=665]+[Word('通历练',664,239,.53)])
        with patch('tab_check.words',return_value=[Word(TRAIN,687,239,.66)]):
            self.assertTrue(labels(a,p,TRAIN))
        for missing in [[],[Word(TRAIN,687,205)],[Word('历练任务',687,239)],
                        [Word(TRAIN,687,239)]*2]:
            with patch('tab_check.words',return_value=missing):
                self.assertRaisesRegex(Stop,'页签文字',labels,a,p,TRAIN)

class NativeWindowTests(TestCase):
    def setUp(self):
        front=gui.GetForegroundWindow()
        style=con.WS_OVERLAPPEDWINDOW
        ex=con.WS_EX_NOACTIVATE|con.WS_EX_TOOLWINDOW
        from client import ct,wt
        box=wt.RECT(0,0,1280,720)
        self.assertTrue(ct.windll.user32.AdjustWindowRectExForDpi(ct.byref(box),style,False,ex,ct.windll.user32.GetDpiForSystem()))
        l,t,r,b=box.left,box.top,box.right,box.bottom
        h=gui.CreateWindowEx(ex,'STATIC','',style,86,112,r-l,b-t,0,0,api.GetModuleHandle(None),None)
        self.addCleanup(gui.DestroyWindow,h)
        self.assertFalse(gui.IsWindowVisible(h))
        home=rect(h)
        self.assertEqual((home[2]-home[0],home[3]-home[1]),(1280,720))
        self.c=c=SimpleNamespace(hwnd=h,front=front,pid=os.getpid(),size=(1280,720),box=home,
            borders=borders(h,home),anchor=(250,92),log=Mock(),guard_pointer=Mock())
        self.assertTrue(any(c.borders))
        self.outer=gui.GetWindowRect(h)
        self.assertEqual(window_box(home,c.borders),self.outer)
        for ctx in (patch.object(api,'GetSystemMetrics',side_effect=[1,1920,1080]),
                    patch.object(api,'GetCursorPos',return_value=c.anchor),
                    patch.object(gui,'SetForegroundWindow',side_effect=AssertionError),
                    patch.object(api,'SetCursorPos',side_effect=AssertionError),
                    patch.object(menu_shield,'preserve_game',side_effect=AssertionError)):
            ctx.start()
            self.addCleanup(ctx.stop)
    def test_align_negative_coordinate_and_cancel(self):
        c=self.c
        with patch.object(menu_shield,'covered_pair',return_value=True):
            with self.assertRaisesRegex(Stop,'F9'):
                with align(c,None,(665,240)):
                    c.placement()
                    self.assertEqual(gui.ClientToScreen(c.hwnd,(443,160)),c.anchor)
                    self.assertTrue(at_box(c,c.box))
                    raise Stop('F9')
        self.assertIsNone(c.placement)
        self.assertEqual(gui.GetWindowRect(c.hwnd),self.outer)
        self.assertEqual(gui.GetForegroundWindow(),c.front)
    def test_cover_lost_before_press(self):
        c=self.c
        with patch.object(menu_shield,'covered_pair',side_effect=[True,True,False]):
            with self.assertRaisesRegex(Stop,'遮住'):
                with align(c,None,(665,240)):c.placement()
        self.assertEqual(gui.GetWindowRect(c.hwnd),self.outer)
    def test_drag_does_not_snap_back(self):
        c=self.c
        move_only(c,shifted_box(c.anchor,(665,240),c.size))
        gui.SetWindowPos(c.hwnd,0,25,25,0,0,con.SWP_NOSIZE|con.SWP_NOZORDER|con.SWP_NOACTIVATE)
        self.assertRaisesRegex(Stop,'未恢复',restore,c,c.box)
        self.assertEqual(gui.GetWindowRect(c.hwnd)[:2],(25,25))

class PlacementTests(TestCase):
    def test_layered_cover_must_be_opaque(self):
        with patch.object(gui,'IsWindowVisible',return_value=True),patch.object(gui,'IsIconic',return_value=False),patch.object(gui,'GetWindowLong',return_value=con.WS_EX_LAYERED),patch.object(menu_shield,'visible_frame',return_value=(0,0,1920,1080)),patch.object(menu_shield.ct.windll.dwmapi,'DwmGetWindowAttribute',return_value=0):
            for alpha,mode,expected in [(255,con.LWA_ALPHA,True),(250,con.LWA_ALPHA,False),(255,con.LWA_COLORKEY,False)]:
                with patch.object(gui,'GetLayeredWindowAttributes',return_value=(0,alpha,mode)):
                    self.assertEqual(menu_shield._covers(77,[(120,15,1700,890)]),expected)

    def test_background_tab_notification_paired_even_on_stop(self):
        import compat_tabs as m
        c=m.CompatCheck.__new__(m.CompatCheck)
        c.hwnd,c.pid,c.front=51,90,52
        c.guard_pointer=Mock()
        c.hold=Mock()
        with patch.object(m,'same_game',return_value=True),patch.object(gui,'GetForegroundWindow',return_value=52),patch.object(m.win32process,'GetWindowThreadProcessId',return_value=(41,22)),patch.object(gui,'PostMessage') as post:
            with self.assertRaisesRegex(Stop,'F9'):
                with c._tab_app():raise Stop('F9')
            self.assertEqual([p.args for p in post.call_args_list],[(51,con.WM_ACTIVATEAPP,i,41) for i in (1,0)])

    def test_hover_brightness_only_on_destination(self):
        from tab_check import steady_hover,DAILY,TRAIN
        from test_tab_check import scene
        a,_=scene(DAILY)
        a[229:250:4,657:707]=140
        b=a.copy()
        b[218:263,536:792]+=52
        steady_hover(a,b,DAILY,TRAIN)
        for x,y in [(665,240),(638,398),(360,240)]:
            changed=b.copy()
            changed[y-52:y+52,x-60:x+60]=230
            self.assertRaises(Stop,steady_hover,a,changed,DAILY,TRAIN)
