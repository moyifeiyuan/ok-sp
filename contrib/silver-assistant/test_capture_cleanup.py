"""Synthetic capture recovery. No real HWND or physical input."""
from unittest import TestCase
from unittest.mock import Mock,patch
import compat_tabs as m
from client import Stop
import grid_lift
from vision import Word


class CaptureRecovery(TestCase):
    def setUp(self):
        self.c=c=object.__new__(m.CompatCheck)
        c.hwnd,c.front,c.pid=88,77,90
        c.guard_pointer,c.log,c.hold,c.notify_menu=Mock(),Mock(),Mock(),Mock()
        self.same=self.enterContext(patch.object(m,'same_game',return_value=True))
        self.front=self.enterContext(patch.object(m.gui,'GetForegroundWindow',return_value=77))
        self.cap=self.enterContext(patch.object(m,'capture_state'))
        self.action=Mock()

    def interval(self,states):
        self.cap.side_effect=[(s,False) for s in states]
        with self.c.interval():self.action()

    def sent(self):
        return [i.args[0] for i in self.c.notify_menu.call_args_list]

    def test_stale_capture_is_released_once_then_stop(self):
        with self.assertRaisesRegex(Stop,'已解除'):self.interval([False,True,True,False])
        self.assertEqual(self.sent(),[True,False,False])
        self.action.assert_called_once()

    def test_persistent_capture_never_repeats_action(self):
        with self.assertRaisesRegex(Stop,'还在捕获'):self.interval([False,True,True,True])
        self.assertEqual(self.sent(),[True,False,False])
        self.action.assert_called_once()

    def test_capture_already_owned_before_entry(self):
        with self.assertRaisesRegex(Stop,'已有'):self.interval([True])
        self.assertEqual(self.sent(),[])
        self.action.assert_not_called()

    def test_recovered_during_recheck(self):
        with self.assertRaisesRegex(Stop,'已解除'):self.interval([False,True,False,False])
        self.assertEqual(self.sent(),[True,False])

    def test_takeover_suppresses_retry(self):
        self.c.guard_pointer.side_effect=[None,Stop('前台已改变')]
        with self.assertRaisesRegex(Stop,'前台已改变'):self.interval([False,True])
        self.assertEqual(self.sent(),[True,False])

    def test_changed_owner_suppresses_retry(self):
        self.same.side_effect=[True,False]
        with self.assertRaises(Stop):self.interval([False,True,True])
        self.assertEqual(self.sent(),[True,False])

    def test_clean_exit(self):
        self.interval([False,False])
        self.assertEqual(self.sent(),[True,False])

    def test_f9_only_normal_unwind(self):
        self.action.side_effect=Stop('F9')
        with self.assertRaisesRegex(Stop,'F9'):self.interval([False])
        self.assertEqual(self.sent(),[True,False])


class ReadLift(TestCase):
    def test_recheck_weak_title_and_distance(self):
        title=[Word('关闭故障电网',168,423,.85),Word('使用液银操控，将电激核心搬运到指',272,464,.9),
               Word('按下重置',165,553,.78)]
        clear=title+[Word('10m',115,522,.8)]
        for prior,expected in [([],10),(['10m'],10),(['11m'],None),(['10m','10m'],None),(['100'],None)]:
            weak=[Word('送闭故障电网',169,423,.72)]+title[1:]+[Word(k,115,522,.56) for k in prior]
            with patch.object(grid_lift,'words',side_effect=[weak,clear]):
                self.assertEqual(grid_lift.objective(None),expected)
        with patch.object(grid_lift,'words',return_value=clear) as read:
            self.assertEqual(grid_lift.objective(None),10)
            read.assert_called_once()
