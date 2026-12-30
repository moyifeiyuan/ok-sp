"""OK-SP adapters on synthetic minimap circles and locally decoded item rows."""
import unittest
import threading
from unittest.mock import Mock, patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import hashlib
import oksp_models as models

import cv2
import numpy as np

import oksp_chest
from oksp_ring import Ring
import oksp_signals as cues
import oksp_receipt as receipt
from client import Stop
from today_run import DailyRun
import chest_run


def world(angle=35, gold=False, length=24):
    y, x = np.ogrid[:1080, :1920]
    radius = np.hypot(x-190, y-142.5)
    degrees = np.degrees(np.arctan2(x-190, 142.5-y))
    a = np.zeros((1080, 1920, 3), np.uint8)
    if not gold:
        a[(80 < radius) & (radius < 83)] = 170
    tip = (radius >= 88) & (radius < 91+length) & (np.abs((degrees-angle+180)%360-180) < 6)
    a[((83 <= radius) & (radius < 89)) | tip] = (70, 183, 230) if gold else (30, 30, 235)
    return a


class Signals(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('oksp_signals.exploring', return_value=True))
        self.c = SimpleNamespace(hold=Mock(), grab=Mock(), direction=lambda a: DailyRun.direction(None, a))

    def test_geometry_and_visibility(self):
        a, b = world(34), world(37)
        red = cues.nearby(a, b)
        self.assertEqual((red['color'], red['reach']), ('red','near'))
        self.assertAlmostEqual(red['angle'], 37, delta=2)
        gold = world(gold=True, length=9)
        self.assertEqual(cues.nearby(gold, gold)['color'], 'gold')
        self.assertEqual(cues.nearby(gold, a)['color'], 'unknown')
        self.assertEqual(cues.nearby(a, None)['color'], 'unknown')
        with patch('oksp_signals.exploring', return_value=False):
            self.assertIsNone(cues.sample(a))
        self.assertIn('物品', cues.describe(cues.nearby(gold, gold)))
        self.assertTrue(cues.agree(Ring('red','far',-179), Ring('red','far',178)))
        self.assertFalse(cues.agree(Ring('red','near',2), Ring('red','near',37)))

    def test_two_red_frames_and_one_missing_tip(self):
        self.c.grab.side_effect = [world(32), world(35)]
        self.c.direction = Mock(side_effect=[(130,32,113), (0,0,0)])
        strength, angle, tip = DailyRun.ring(self.c, 2)
        self.assertEqual((strength, tip), (130, 113))
        self.assertAlmostEqual(angle, 35, delta=2)
        self.c.hold.assert_called_once()

    def test_unreliable_heading_cannot_drive(self):
        for frames in [[world(), world(-60)], [world(), world(gold=True)]]:
            self.c.grab.side_effect = frames
            with self.assertRaises(Stop):
                DailyRun.ring(self.c, 2)
        self.c.grab.side_effect = [world(gold=True), world(gold=True)]
        self.assertIsNone(DailyRun.ring(self.c, 2))
        self.c.grab.side_effect = [world()]
        self.c.direction = Mock(return_value=(90,-117,100))
        with self.assertRaisesRegex(Stop,'冲突'):
            DailyRun.ring(self.c, 2)


class Receipt(unittest.TestCase):
    def test_raw_adapter_threshold_position_and_restore(self):
        a = np.zeros((1080,1920,3), np.uint8)
        cv2.rectangle(a,(1640,410),(1680,430),(250,250,250),-1)
        box = [[70,20],[276,20],[276,52],[70,52]]
        class Engine:
            text_score = .5
            confidence = .94
            def __call__(self, img, use_cls, text_score):
                self.text_score = text_score
                return [(box, '盎司x5', self.confidence)], None
        engine = Engine()
        with patch('oksp_receipt.ocr_engine', return_value=engine), patch('oksp_models.optional', return_value=None):
            task = receipt.LocalOCR()
            self.assertEqual(oksp_chest.read_items(a, task).rows, (('盎司', 5),))
            self.assertEqual(engine.text_score, .5)
            engine.confidence = .79
            self.assertEqual(oksp_chest.read_items(a, task).kind,'unsure')
            engine.confidence = .96
            box[1][0] = box[2][0] = 296
            self.assertEqual(oksp_chest.read_items(a, task).kind,'unsure')

    def test_decoder_probe(self):
        dec = SimpleNamespace(character=['blank','一','二'], decode=Mock())
        engine = SimpleNamespace(text_recognizer=SimpleNamespace(postprocess_op=dec))
        dec.decode.return_value = [('一二', .9), ('一', .9)]
        self.assertFalse(receipt.padded_mean(engine))
        dec.decode.return_value = [('一二', .6), ('一', .45)]
        self.assertTrue(receipt.padded_mean(engine))
        dec.character.append('单词')
        self.assertFalse(receipt.padded_mean(engine))

    def test_veto_only_never_credit_or_stitch(self):
        item = lambda n: oksp_chest.Items('shown', (('盎司', n), ('反应金晶体',5),('滚动的物品',4)))
        row = {'晶体':5, '盎司':1000}
        with patch.object(oksp_chest,'read_items', return_value=item(1000)) as ok:
            with patch.object(chest_run,'toast', return_value={}):
                self.assertIsNone(chest_run.proof([None]*2))
            data = receipt.cross_check([None]*2,[row,{}])
            self.assertEqual(data['matching_frames'], {'晶体':1,'盎司':1})
            self.assertFalse(data['conflict'])
            with patch.object(chest_run,'toast', side_effect=[row,row,{}]):
                ok.side_effect = [item(1000), oksp_chest.Items(), item(100)]
                self.assertIsNone(chest_run.proof([None]*3))
            ok.side_effect = [oksp_chest.Items('shown',(('盎司',2),('益司',2)))]
            self.assertTrue(receipt.cross_check([None],[{}])['conflict'])
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(Stop):
                receipt.cross_check([None],[{}],cancel)


class ModelSelection(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = root/'local'
        self.source.mkdir()
        self.target = root/'models'
        self.enterContext(patch.object(models,'DIRECTORY',self.target))
        self.enterContext(patch.object(models,'version',return_value='1.2.3'))
        data = b'data'
        self.enterContext(patch.object(models,'FILES',{'nested/one': (4,hashlib.sha256(data).hexdigest())}))
        (self.source/'nested').mkdir()
        (self.source/'nested/one').write_bytes(data)
        (self.source/'other.py').write_bytes(b'not imported')
        models.optional.cache_clear()
        self.addCleanup(models.optional.cache_clear)

    def test_selects_data_only_never_overwrites(self):
        self.assertIsNone(models.optional())
        models.install(self.source)
        self.assertEqual((self.target/'nested/one').read_bytes(),b'data')
        self.assertFalse((self.target/'other.py').exists())
        with self.assertRaises(FileExistsError):
            models.install(self.source)
        with patch.object(models,'version',return_value='unknown'):
            self.assertIsNone(models.optional())
        models.optional.cache_clear()
        (self.target/'nested/one').write_bytes(b'fake')
        self.assertIsNone(models.optional())

    def test_invalid_or_missing_files_do_not_install(self):
        for bad in (b'fake', b'x'):
            (self.source/'nested/one').write_bytes(bad)
            with self.assertRaises(ValueError):
                models.install(self.source)
            self.assertFalse(self.target.exists())
        (self.source/'nested/one').unlink()
        with self.assertRaises(ValueError):
            models.install(self.source)
        self.assertFalse(self.target.exists())

    def test_secondary_engine_only(self):
        engine = Mock(return_value=(None, None))
        engine.text_recognizer = None
        with patch('oksp_models.optional', return_value=engine), patch('oksp_receipt.ocr_engine') as original:
            adapter = receipt.LocalOCR()
            adapter.ocr(frame=np.zeros((100,200,3),np.uint8), threshold=.3, log=False, screenshot=False)
            original.assert_not_called()
            self.assertEqual(adapter.backend, models.V6)
            engine.assert_called_once()
