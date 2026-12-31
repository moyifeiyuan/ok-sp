"""Offline movement safety tests. No window lookup, capture or real input."""
from threading import Lock
from unittest import TestCase
from unittest.mock import Mock,patch

from bg_capture import WindowFrames
from client import Stop,con,gui,win32process
from resumable import recoverable
from today_run import DailyRun


class KeyReleaseTests(TestCase):
    def setUp(self):
        self.now=0.
        self.messages=[]
        self.fail=set()
        self.c=c=DailyRun.__new__(DailyRun)
        c.hwnd,c.pid=15,17
        c.check,c.guard_pointer,c.log=Mock(),Mock(),Mock()
        c.hold=Mock(side_effect=self.advance)
        c.in_room=Mock(return_value=True)
        c.frames=Mock()
        self.enterContext(patch('today_run.exploring',return_value=True))
        self.enterContext(patch('today_run.monotonic',lambda:self.now))
        self.enterContext(patch('background.monotonic',lambda:self.now))
        self.enterContext(patch('background.sleep',self.advance))
        self.enterContext(patch('bg_probe.monotonic',lambda:self.now))
        self.enterContext(patch.object(gui,'IsWindow',return_value=True))
        self.enterContext(patch.object(win32process,'GetWindowThreadProcessId',return_value=(1,c.pid)))
        self.enterContext(patch.object(gui,'SendMessageTimeout',side_effect=self.send))

    def advance(self,seconds):
        self.now+=seconds

    def send(self,hwnd,msg,vk,bits,flags,timeout):
        self.assertEqual(hwnd,self.c.hwnd)
        self.assertIn(msg,(con.WM_KEYDOWN,con.WM_KEYUP))
        up=msg==con.WM_KEYUP
        self.assertEqual(bits>>30,3 if up else 0)
        event=('-' if up else '+')+chr(vk)
        self.messages.append((event,self.now,timeout))
        return int(event not in self.fail),0

    def keys(self):
        return [event for event,_,_ in self.messages]

    def test_frozen_capture_respects_remaining_time_including_keydown(self):
        frames=WindowFrames.__new__(WindowFrames)
        frames.lock,frames.ready,frames.problem=Lock(),Mock(),''
        frames.ready.wait.side_effect=self.advance
        self.c.frames=frames
        self.c.world=Mock()
        self.c.guard_pointer.side_effect=lambda:self.advance(.012)
        with patch('bg_capture.time') as clock:
            clock.monotonic.side_effect=lambda:self.now
            with self.assertRaisesRegex(Stop,'没有新画面'):
                self.c.walk('WA',.12)
        self.assertEqual(self.keys(),['+W','+A','-A','-W'])
        self.assertAlmostEqual(self.now,.12)
        self.assertLessEqual(self.messages[1][2],96)
        self.assertAlmostEqual(frames.ready.wait.call_args.args[0],.046)
        self.c.hold.assert_not_called()

    def test_hotel_stall_releases_before_reporting(self):
        def freeze(check,timeout):
            if timeout==3.5:return object()  # lobby verification
            self.assertLessEqual(timeout,.12)
            self.advance(timeout)
            raise Stop('没有新画面')
        self.c.frames.next.side_effect=freeze
        with self.assertRaisesRegex(Stop,'没有新画面'):
            self.c.hmove('SD',.12)
        self.assertEqual(self.keys(),['+S','+D','-D','-S'])
        self.assertAlmostEqual(self.now,.12)

    def test_first_release_timeout_does_not_skip_remaining_key(self):
        self.fail={'-A'}
        with self.assertRaisesRegex(Stop,'复位失败') as caught:
            self.c.walk('WA',.12)
        self.assertFalse(recoverable(caught.exception))
        self.assertEqual(self.keys(),['+W','+A','-A','-W'])
        self.assertAlmostEqual(self.messages[2][1],.12)
        self.assertIsNone(self.c.key_deadline)

    def test_all_failed_releases_reported_after_cleanup(self):
        self.fail={'-A','-W'}
        with self.assertRaisesRegex(Stop,'VK 65.*VK 87'):
            self.c.hmove('WA',.04)
        self.assertEqual(self.keys(),['+W','+A','-A','-W'])

    def test_ambiguous_keydown_gets_its_own_keyup(self):
        self.fail={'+A'}
        with self.assertRaisesRegex(Stop,'响应超时'):
            self.c.walk('WA',.12)
        self.assertEqual(self.keys(),['+W','+A','-A','-W'])
        self.c.hold.assert_not_called()

    def test_tap_down_timeout_releases_once(self):
        self.fail={'+F'}
        with self.assertRaisesRegex(Stop,'响应超时'):
            self.c.tap('F')
        self.assertEqual(self.keys(),['+F','-F'])

    def test_cancel_mid_step_releases_all(self):
        self.c.hold.side_effect=Stop('按下 F9')
        with self.assertRaisesRegex(Stop,'F9'):
            self.c.walk('WD',.7)
        self.assertEqual(self.keys(),['+W','+D','-D','-W'])
        self.c.hold.assert_called_once()

    def test_jump_release_failure_still_cleans_up_direction_pair(self):
        from ash_flow import step_over
        self.fail={'- ','-A'}
        with self.assertRaisesRegex(Stop,'复位失败'):
            step_over(self.c,'WA')
        self.assertEqual(self.keys(),['+W','+A','+ ','- ','-A','-W'])
        self.assertAlmostEqual(self.now,.33)

    def timeout(self,*,key='D',always=False,code=1460,physical=False,front=91,changed=False):
        self.enterContext(patch('background.down',return_value=physical))
        self.enterContext(patch.object(gui,'GetForegroundWindow',return_value=front))
        self.enterContext(patch.object(gui,'IsIconic',return_value=False))
        def send(*args):
            result=self.send(*args)
            if self.keys()[-1]=='-'+key and (always or self.keys().count('-'+key)==1):
                if changed:win32process.GetWindowThreadProcessId.return_value=(1,self.c.pid+1)
                raise gui.error(code,'SendMessageTimeout','timeout')
            return result
        gui.SendMessageTimeout.side_effect=send

    def test_slow_key_up_cleaned_only_after_other_keys_stop(self):
        self.timeout()
        with self.assertRaisesRegex(Stop,'1460.*窗口有响应') as failure:
            self.c.walk('SD',.12)
        self.assertEqual(self.keys(),['+S','+D','-D','-S','-D'])
        self.assertEqual([m[2] for m in self.messages[-3:]],[100]*3)
        self.assertFalse(recoverable(failure.exception))

    def test_cleanup_is_bounded_even_if_still_unresponsive(self):
        self.timeout(always=True)
        with self.assertRaisesRegex(Stop,'补发松键未确认'):
            self.c.walk('D',.12)
        self.assertEqual(self.keys(),['+D']+['-D']*6)
        self.assertLessEqual(self.now,.12+1.55)

    def test_second_timeout_still_releases_without_resuming(self):
        self.timeout(always=True)
        fail=gui.SendMessageTimeout.side_effect
        def stall(*args):
            if self.keys().count('-D')>=2:return self.send(*args)
            return fail(*args)
        gui.SendMessageTimeout.side_effect=stall
        with self.assertRaisesRegex(Stop,'窗口有响应') as err:self.c.walk('D',.12)
        self.assertFalse(recoverable(err.exception))
        self.assertEqual(self.keys(),['+D','-D','-D','-D'])
        self.assertGreater(self.now,.12)

    def test_late_takeover_cancels_further_cleanup(self):
        self.timeout(always=True)
        gui.GetForegroundWindow.side_effect=[91,15]
        with self.assertRaisesRegex(Stop,'现场变化'):self.c.walk('D',.12)
        self.assertEqual(self.keys(),['+D','-D','-D'])

    def test_chord_budget_shared_after_all_first_releases(self):
        self.timeout()
        def stall(*args):
            self.send(*args)
            if args[1]==con.WM_KEYUP:
                self.advance(.1)
                raise gui.error(1460,'SendMessageTimeout','timeout')
            return 1,0
        gui.SendMessageTimeout.side_effect=stall
        with self.assertRaisesRegex(Stop,'VK 68.*VK 87'):self.c.walk('WD',.12)
        self.assertEqual(self.keys()[:6],['+W','+D','-D','-W','-D','-W'])
        self.assertLessEqual(self.now,.12+.2+1.55)
        self.assertTrue(all(k.startswith('-') for k in self.keys()[2:]))

    def test_never_repeat_action_release_or_denial(self):
        self.timeout(key='F')
        with self.assertRaisesRegex(Stop,'1460'):self.c.tap('F')
        self.timeout(code=5)
        with self.assertRaisesRegex(Stop,'复位失败'):self.c.walk('D',.12)
        self.assertEqual(self.keys(),['+F','-F','+D','-D'])

    def test_skip_cleanup_on_takeover_physical_key_or_replacement(self):
        for condition in [dict(front=15),dict(front=0),dict(physical=True),dict(changed=True)]:
            self.messages.clear()
            self.timeout(**condition)
            with self.assertRaisesRegex(Stop,'现场变化'):self.c.walk('D',.12)
            self.assertEqual(self.keys(),['+D','-D'])
