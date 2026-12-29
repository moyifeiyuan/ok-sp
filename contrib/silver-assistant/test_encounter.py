import unittest
from unittest.mock import patch
import tasks as t

class Encounter:
    def sleep(self,seconds):pass
    def check(self):pass
    def log(self,note):pass
    def __init__(self,frames):
        self.events=[]
        self.preview=False
        self.frames=iter(frames)
    def grab(self):
        self.frame=next(self.frames,'end')
        return self.frame
    def fire(self,key,hold):
        self.events.append((key,self.frame))

class EncounterTests(unittest.TestCase):
    def dispatch(self,c):
        with patch.object(t,'exploring',lambda a:a=='world'),patch.object(t,'hp_bar',lambda a:a=='fight'),patch.object(t,'combat_hud',lambda a:a=='fight'),patch.object(t,'daily',return_value='checked') as daily:
            result=t.battle(c,90,True,False,True)
            return result,daily.call_count

    def test_resume(self):
        c=Encounter(['fight','fight','gap','gap','fight','fight','fight','world','world','world','world'])
        self.assertEqual(self.dispatch(c),('checked',1))
        self.assertEqual(c.events,[('E','fight'),('左键','fight')])

    def test_no_single_frame_restart(self):
        c=Encounter(['fight','fight','gap','fight','gap','fight','gap'])
        self.assertEqual(self.dispatch(c)[1],0)
        self.assertEqual(c.events,[('E','fight')])

    def test_no_stale_attack(self):
        c=Encounter(['fight','gap','world','world','world','world'])
        self.assertEqual(self.dispatch(c),('checked',1))
        self.assertFalse(c.events)
