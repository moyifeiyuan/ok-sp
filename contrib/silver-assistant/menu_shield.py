"""Keep only the game's exposed edges visually still during brief menu alignment."""
from contextlib import contextmanager,nullcontext
from bg_capture import window_box,visible_frame
from client import gui,api,con,ct,Stop,cv2
from bg_pointer import at_box,move_only,restore,shifted_box,client_point,same_game,covered

@contextmanager
def preserve_game(c,a):
    if covered(c.front):
        yield None
        return
    from PIL import Image,ImageWin
    from os import getpid
    dib=ImageWin.Dib(Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB)))
    def display(h,msg,wp,lp):
        if msg==con.WM_PAINT:
            dc,ps=gui.BeginPaint(h)
            try:dib.draw(dc,(0,0,*c.size))
            finally:gui.EndPaint(h,ps)
            return 0
        if msg==con.WM_MOUSEACTIVATE:return 4
        return gui.DefWindowProc(h,msg,wp,lp)
    wc=gui.WNDCLASS()
    wc.lpszClassName='SilverPagePreview'+str(getpid())
    wc.hInstance=api.GetModuleHandle(None)
    wc.lpfnWndProc=display
    atom=gui.RegisterClass(wc)
    h=None
    try:
        ex=con.WS_EX_NOACTIVATE|con.WS_EX_TOOLWINDOW
        h=gui.CreateWindowEx(ex,atom,'银城助手 · 仅保留游戏画面',con.WS_POPUP,
                             0,0,*c.size,0,0,wc.hInstance,None)
        above=gui.GetWindow(c.hwnd,con.GW_HWNDPREV)
        if not above or above==h:raise Stop('无法确认遮挡次序，不移动游戏')
        gui.SetWindowPos(h,above,0,0,*c.size,con.SWP_NOACTIVATE|con.SWP_SHOWWINDOW)
        gui.UpdateWindow(h)
        if gui.GetWindow(c.hwnd,con.GW_HWNDPREV)!=h:raise Stop('遮挡不完整，未移动游戏')
        yield h
    finally:
        if h and gui.IsWindow(h):gui.DestroyWindow(h)
        gui.UnregisterClass(wc.lpszClassName,wc.hInstance)

def _covers(hwnd,boxes):
    from ctypes import wintypes as wt
    if not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd):return False
    flags=gui.GetWindowLong(hwnd,con.GWL_EXSTYLE)
    if flags&con.WS_EX_TRANSPARENT:return False
    if flags&con.WS_EX_LAYERED:
        try:_,alpha,mode=gui.GetLayeredWindowAttributes(hwnd)
        except gui.error:return False
        if alpha!=255 or mode!=con.LWA_ALPHA:return False
    visible=visible_frame(hwnd)
    if not visible:return False
    l,t,r,b=visible
    if not all(l<=x<u<=r and t<=y<v<=b for x,y,u,v in boxes):return False
    hidden=wt.DWORD()
    status=ct.windll.dwmapi.DwmGetWindowAttribute(
        wt.HWND(hwnd),14,ct.byref(hidden),ct.sizeof(hidden))  # DWMWA_CLOAKED
    return status==0 and not hidden.value

def covered_pair(c,origin,target):
    # No full-screen surrogate for an ordinary window. A maximised window
    # between the current app and the game may also cover both placements.
    if gui.GetForegroundWindow()!=c.front or api.GetSystemMetrics(con.SM_CMONITORS)!=1:
        return False
    x,y,u,v=api.GetMonitorInfo(api.MonitorFromPoint((0,0)))['Work']
    boxes=[]
    for box in (origin,target):
        l,t,r,b=window_box(box,c.borders)
        boxes.append((max(l,x),max(t,y),min(r,u),min(b,v)))
    h=c.hwnd
    try:
        for _ in range(128):
            h=gui.GetWindow(h,con.GW_HWNDPREV)
            if not h or h==c.hwnd:return False
            if _covers(h,boxes):return True
    except (gui.error,OSError):
        return False
    return False

@contextmanager
def align(c,a,point):
    c.guard_pointer()
    origin=c.box
    if api.GetSystemMetrics(con.SM_CMONITORS)!=1 or not at_box(c,origin) or ct.windll.user32.IsZoomed(c.hwnd):
        raise Stop('请使用单屏、未最大化的普通窗口或无边框游戏窗口')
    full=origin==(0,0,api.GetSystemMetrics(0),api.GetSystemMetrics(1)) and not any(getattr(c,'borders',()))
    pixel=client_point(point,c.size)
    target=shifted_box(c.anchor,point,c.size)
    def check_cover():
        if not full and not covered_pair(c,origin,target):
            raise Stop('请用最大化的前台窗口遮住游戏原位和对齐位置，未点击')
    check_cover()
    with (preserve_game(c,a) if full else nullcontext()) as cover:
        def verify():
            if cover:
                if not gui.IsWindowVisible(cover) or gui.GetWindow(c.hwnd,con.GW_HWNDPREV)!=cover:
                    raise Stop('窗口遮挡发生变化，已停止')
            elif not full:check_cover()
            elif not covered(c.front):raise Stop('窗口遮挡已改变')
            if gui.ScreenToClient(c.hwnd,api.GetCursorPos())!=pixel:
                raise Stop('指针位置未重合，已停止')
        try:
            c.guard_pointer()
            check_cover()
            move_only(c,target)
            if not at_box(c,target):raise Stop('游戏未到达预期位置')
            c.box=target
            c.placement=verify
            c.guard_pointer()
            yield
        finally:
            c.placement=None
            c.box=origin
            restore(c,origin)
            if same_game(c):c.log('后台游戏窗口已恢复原位')
