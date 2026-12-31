from dataclasses import replace
from unittest.mock import patch
from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json
import special_approach as hints
from test_map_fixture import MapCase


class IndexTest(TestCase):
    def test_missing_changed_and_stale_index_never_grants_an_endpoint(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            path=base/hints._NAME
            raw=json.dumps(dict(version=1,revision="demo",links={"7":dict(kind="rail")})).encode()
            with patch.object(hints.st,"BASE",base),patch.object(hints.st,"REV","demo"), \
                    patch.object(hints,"_DIGEST",sha256(raw).hexdigest()):
                self.assertFalse(hints.index())
                path.write_bytes(raw)
                self.assertEqual(hints.index()[0][0],"7")
                with patch.object(hints.st,"REV","other"):
                    self.assertFalse(hints.index())
                path.write_bytes(raw+b"!")
                self.assertFalse(hints.index())


class GuideTest(MapCase):
    def test_rail_view_requires_same_setup_and_does_not_claim_grip(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'rail-view-v1.json'
            data=dict(revision=hints.st.REV,instance=78,gates='demo',moves=hints._DIGEST,setup='1',
                      views={'street':dict(origin=[1,2,3],target=[11,14,300],bearing=52,elevation=55)})
            path.write_bytes(json.dumps(data).encode())
            self.enterContext(patch.object(hints.st,'BASE',Path(tmp)))
            self.enterContext(patch.object(hints,'_RAIL',sha256(path.read_bytes()).hexdigest()))
            def view(key='1',x=1,instance=78):
                return hints.rail_views([dict(kind='rail',setup=key)],SimpleNamespace(x=x,y=2),
                                        gate_digest='demo',instance=instance)
            self.assertEqual(view()[0]['target'],[11,14,300])
            self.assertFalse(view()[0]['interact'])
            self.assertFalse(view()[0]['verified'])
            self.assertFalse(view('2') or view(x=26) or view(instance=90))
            path.write_bytes(b'bad')
            self.assertFalse(view())

    def test_closed_panel_only_defers_lift_at_reviewed_origin(self):
        m=self.at.db['GT0001']
        lift=dict(kind='ascent',source=[132,126,99],target=[148,135,740],trigger=5.12)
        review=dict(revision=hints.st.REV,moves=hints._DIGEST,gates='demo',
                    entries=[dict(instance=15,setup='110',origins=[[124,101]],checks=27,plane_gap_min=8.)])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'street-review-v1.json'
            path.write_text(json.dumps(review),encoding='utf8')
            self.enterContext(patch.object(hints.st,'BASE',Path(tmp)))
            self.enterContext(patch.object(hints,'_STREET',sha256(path.read_bytes()).hexdigest()))
            self.enterContext(patch.object(hints,'index',return_value=[('110',lift)]))
            def view(x=124,closed=True,instance=15,digest='demo'):
                return hints.street_review(m,SimpleNamespace(x=x,y=101),closed=closed,
                                          instance=instance,gate_digest=digest)[0]
            self.assertIn('defer',view())
            for result in (view(126),view(closed=False),view(instance=16),view(digest='old')):
                self.assertNotIn('defer',result)
                self.assertFalse(result['connected'])
            path.write_bytes(b'{}')
            self.assertNotIn('defer',view())

    def test_lift_and_rail_are_separate_and_never_prove_height(self):
        m=replace(self.at.db["BX0104"],access="upper")
        lift=dict(kind="ascent",source=[132,126,99],target=[148,135,740],trigger=5.12)
        rail=dict(kind="rail",source=[210,210,1800],target=[140,110,620],trigger=None)
        items=(("110",lift),("211",rail))
        with patch.object(hints,"index",return_value=items):
            result=hints.candidates(m,pose=SimpleNamespace(x=132,y=126))
            self.assertEqual([r["setup"] for r in result],["110","211"])
            self.assertTrue(result[0]["within_trigger_xy"])
            self.assertIsNone(result[1]["within_trigger_xy"])
            self.assertEqual(result[1]["near"],rail["target"])
            self.assertFalse(any(r["connected"] or r["verified"] for r in result))
            self.assertFalse(hints.candidates(replace(m,access="")))
            self.assertFalse(hints.candidates(replace(m,floor="indoor")))
            self.assertFalse(hints.candidates(replace(m,z=1400)))
            self.assertFalse(hints.candidates(replace(m,x=310)))
            result[0]["target"][0]=999
            self.assertEqual(lift["target"][0],148)
