"""Exercise the synchronous menu path without sending any desktop input."""
from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock,patch

from client import Stop,con
import compat_tabs as m
from resumable import recoverable
from test_tab_check import scene


class MenuReleaseTests(TestCase):
    def setUp(self):
        c=self.c=object.__new__(m.CompatCheck)
        self.a,_=scene(m.DAILY)
        c.hwnd=88
        c.pid=45
        c.size=(1920,1080)
        c.box=(0,0,1920,1080)
        c.check=Mock()
        c.guard_pointer=Mock()
        c.frames=Mock()
        c.frames.next.return_value=self.a
        c.hold=Mock()
        c.log=Mock()
        c.interval=nullcontext
        self.enterContext(patch.object(m,'align',return_value=nullcontext()))
        self.enterContext(patch.object(m.gui,'WindowFromPoint',return_value=77))
        self.enterContext(patch.object(m.gui,'ClientToScreen',return_value=(940,550)))
        self.enterContext(patch.object(m.gui,'IsWindow',return_value=True))
        self.owner=self.enterContext(patch.object(m.win32process,'GetWindowThreadProcessId',return_value=(12,45)))
        self.send=self.enterContext(patch.object(m.gui,'SendMessageTimeout'))

    def attempt(self):
        self.c._click(self.a,(665,240),'tab',lambda _:None)

    def sent(self):
        return [(x.args[0],x.args[1]) for x in self.send.call_args_list]

    def test_down_timeout_attempts_one_up_without_retrying_press(self):
        self.send.side_effect=[(1,0),(0,0),(1,0)]
        with self.assertRaises(m.PressUnconfirmed) as caught:self.attempt()
        self.assertFalse(recoverable(caught.exception))
        self.assertEqual(self.sent(),[(88,con.WM_MOUSEMOVE),(88,con.WM_LBUTTONDOWN),(88,con.WM_LBUTTONUP)])

    def test_input_changed_before_press_does_not_emit_release(self):
        self.send.return_value=(1,0)
        self.c.check.side_effect=[None,Stop('前台窗口变化')]
        with self.assertRaisesRegex(Stop,'前台'):self.attempt()
        self.assertEqual(self.sent(),[(88,con.WM_MOUSEMOVE)])

    def test_reused_handle_receives_no_cleanup(self):
        self.send.side_effect=[(1,0),(0,0)]
        self.owner.side_effect=[(12,45),(12,45),(12,46)]
        with self.assertRaisesRegex(Stop,'复位失败') as caught:self.attempt()
        self.assertFalse(recoverable(caught.exception))
        self.assertEqual(self.sent(),[(88,con.WM_MOUSEMOVE),(88,con.WM_LBUTTONDOWN)])

    def test_cancel_while_held_still_sends_release(self):
        self.send.return_value=(1,0)
        self.c.hold.side_effect=[None,Stop('指针移动或实体鼠标按下')]
        with self.assertRaisesRegex(Stop,'指针'):self.attempt()
        self.assertEqual(self.sent(),[(88,con.WM_MOUSEMOVE),(88,con.WM_LBUTTONDOWN),(88,con.WM_LBUTTONUP)])
