"""Follow the external pointer with a covered game window. Never move the pointer."""
from contextlib import contextmanager,nullcontext
from time import monotonic
from threading import Event,Thread
from client import api,gui,con,ct,down,Stop,win32process
from bg_pointer import at_box,move_only,restore,shifted_box,distance
from menu_shield import covered_pair
from compat_tabs import CompatCheck,foreground_state
from tab_check import DAILY,TRAIN,TARGET,steady_hover,capture_state
from background import Background,packed


def jumped_to_center(previous,current,elapsed,boxes):
    if elapsed<0 or elapsed>.060 or distance(previous,current)<96:return False
    return any(distance(current,((l+r)//2,(t+b)//2))<=2 for l,t,r,b in boxes)


class CursorWatch:
    """Sample only during menu actions. Retain a stage name, never a cursor trace."""
    def __init__(self,reader):
        self.reader=reader
        self.stage=None
        self.reason=None
        self.stop=Event()

    def sample(self):
        try:
            desktop=(0,0,api.GetSystemMetrics(0),api.GetSystemMetrics(1))
            prev,stamp=api.GetCursorPos(),monotonic()
            self.ready.set()
            while not self.stop.wait(.005):
                pos,now=api.GetCursorPos(),monotonic()
                c=self.reader
                if jumped_to_center(prev,pos,now-stamp,(desktop,self.home,c.box)):
                    self.reason='检测到指针突然回中，已停止后续操作。阶段 '+self.stage
                    return
                prev,stamp=pos,now
        except Exception:
            self.reason='无法检查桌面指针，停止后台菜单操作'
        finally:self.ready.set()

    def check(self):
        if self.reason:raise Stop(self.reason)

    @contextmanager
    def watch(self,stage):
        self.check()
        self.home=self.reader.box
        self.stage=stage
        self.ready=Event()
        self.stop.clear()
        worker=Thread(target=self.sample,daemon=True,name='MenuCursorCheck')
        worker.start()
        try:
            if not self.ready.wait(.5):raise Stop('未能启动菜单指针检查')
            self.check()
            yield
        finally:
            self.stop.set()
            worker.join()
            if self.reason:self.reader.log(self.reason)
        self.check()


class Drift(Stop):
    """No button was sent. It is safe to sample a new frame."""


class UnconfirmedClick(Stop):
    """An error after delivery must never trigger a blind retry."""


class MovingTabs(CompatCheck):
    active=False
    _queued=False
    _watch=None

    def __enter__(self):
        self._watch=CursorWatch(self)
        return super().__enter__()

    def _monitor(self,stage):
        return self._watch.watch(stage) if self._watch else nullcontext()

    def _stage(self,stage):
        if self._watch:self._watch.stage=stage

    def key(self,key,queued=False):
        with self._monitor('打开菜单 F2' if key=='F2' else '退出菜单 Esc'):
            return super().key(key,queued)

    def notify_menu(self,active):
        self._stage('菜单激活通知' if active else '菜单失活通知')
        return super().notify_menu(active)

    def post(self,msg,wp,lp,release=False):
        if self._queued:
            return Background.post(self,msg,wp,lp,release)
        return super().post(msg,wp,lp,release)

    def check(self):
        if self._watch:self._watch.check()
        super().check()
        if down(con.VK_F10):raise Stop('F10 已停止')

    def begin(self):
        self.guard_pointer()

    def guard_pointer(self):
        self.verify()
        if self.active and gui.GetForegroundWindow()!=self.front:
            raise Stop('前台窗口变化，已取消本次移窗')

    @contextmanager
    def following(self):
        self.guard_pointer()
        self.owner=foreground_state()
        self.front=self.owner[0]
        if any(win32process.GetWindowThreadProcessId(w)[1]==self.pid for w in self.owner if w):
            raise Stop('游戏正在接管输入')
        origin=self.box
        if self.active or not at_box(self,origin) or ct.windll.user32.IsZoomed(self.hwnd):
            raise Stop('游戏窗口不支持动态定位')
        self.active=True
        self.motion=0
        self.gesture_motion=0
        self.peak=0
        self._placement_box=self._original_box=origin
        try:
            yield
        finally:
            self.active=False
            self.box=origin
            self._stage('游戏窗口复位')
            restore(self,origin)
            self.log(f'已复位，移窗 {self.motion} 次，定位偏差 {self.peak}px，投递后鼠标位移 {self.gesture_motion}px')

    def align_now(self,point,*,hover=False,tab=False):
        self._stage('游戏窗口对齐')
        pixel=self.point(point)
        # Only the two broad, verified tabs have a larger safe interior.
        tx,ty=(round(self.size[0]*30/1920),round(self.size[1]*12/1080)) if tab else (2,2)
        for _ in range(1 if hover else 6):
            self.guard_pointer()
            pt=api.GetCursorPos()
            over=gui.WindowFromPoint(pt)
            if not over or win32process.GetWindowThreadProcessId(over)[1]==self.pid:
                raise Stop('指针位于游戏上，未继续')
            dest=shifted_box(pt,point,self.size)
            if not covered_pair(self,self._original_box,dest):raise Stop('游戏窗口没有被完整遮挡')
            if not at_box(self,self.box):raise Stop('游戏窗口位置已变化')
            # Resample after the comparatively slow DWM cover check.
            # Only a full-screen cover also covers the new placement.
            if not any(self.borders) and self.size==(api.GetSystemMetrics(0),api.GetSystemMetrics(1)):
                from bg_pointer import covered
                if covered(self.front):
                    pt=api.GetCursorPos()
                    dest=shifted_box(pt,point,self.size)
            if dest!=self.box:
                move_only(self,dest)
                if not at_box(self,dest):raise Stop('游戏移窗未落位')
                self.box=dest
                self.motion+=1

            actual=gui.ScreenToClient(self.hwnd,api.GetCursorPos())
            drift=distance(actual,pixel)
            if hover:return
            if abs(actual[0]-pixel[0])<=tx and abs(actual[1]-pixel[1])<=ty:
                self.peak=max(self.peak,drift)
                return
        raise Drift(f'动态定位超出容差 {drift}，未点击')

    def click_tab(self,a,source,dest):
        if (source,dest) not in ((DAILY,TRAIN),(TRAIN,DAILY)):raise Stop('限定可逆页签')
        return self._deliver(TARGET[dest],lambda b:steady_hover(a,b,source,dest),tab=True)

    def _click(self,a,point,name,validate):
        # Existing daily/growth callers supply their own target-specific screen checks.
        return self._deliver(point,validate,tab=False)

    def _deliver(self,point,validate,*,tab):
        lp=packed(*self.point(point))
        attempted=False
        try:
            with self._monitor('菜单定位'), self.following(), (self._tab_app() if tab and any(self.borders) else nullcontext()), self.interval():
                # Read before shifting. A partly off-screen client may stop producing WGC frames.
                for attempt in range(3):
                    started=monotonic()
                    b=self.frames.next(self.check,1.2)
                    try:
                        validate(b)
                    except Stop as exc:
                        if not tab or '页签或内容发生变化' not in str(exc) or attempt==2:raise
                        self.hold(.06)
                        continue
                    self.align_now(point,hover=True)
                    self.post(con.WM_MOUSEMOVE,con.MK_LBUTTON,lp)
                    self.hold(.024)
                    try:
                        self.align_now(point,tab=tab)
                        if monotonic()-started>.75:raise Drift('画面已过期，未点击')
                        break
                    except Drift:
                        if attempt==2:raise
                        # Revalidate at home. No press has been sent yet.
                        restore(self,self._original_box)
                        self.box=self._original_box
                self.guard_pointer()
                self._dispatch_point=point
                self._queued=True
                try:
                    self.post(con.WM_MOUSEMOVE,con.MK_LBUTTON,lp)
                    self._stage('后台左键')
                    start_pos=api.GetCursorPos()
                    # Post the pair back to back on the same HWND. No synchronous
                    # game frame or pointer movement between down and release.
                    self.post(con.WM_LBUTTONDOWN,con.MK_LBUTTON,lp)
                    attempted=True
                finally:
                    try:
                        if attempted:
                            try:self.post(con.WM_LBUTTONUP,0,lp,True)
                            except Stop as exc:raise Stop('左键复位失败，停止任务') from exc
                    finally:
                        self._queued=False
                        self._dispatch_point=None
                self.hold(.055)
                self.gesture_motion=distance(start_pos,api.GetCursorPos())
                if capture_state(self)[0]:raise Stop('鼠标捕获未解除')
            self.hold(1.)
        except Stop as exc:
            if attempted:raise UnconfirmedClick('点击后需核实结果，未重发。'+str(exc)) from exc
            raise
        return True
