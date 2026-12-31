"""Offline tests without input, private screenshots, map resources or network."""
import json,threading
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np
import atlas_store as store,atlas_job
import point_import as pi,safe_clues,safe_task
import chest_run as cr
import silver_api
from client import Stop
from test_map_fixture import MapCase

class Mixed(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id='SP1',code='0027')
        self.at.db['SP1']=self.m
        self.c=Mock()
        self.enterContext(patch('atlas_store.REV',safe_clues.REVISION))
        self.enterContext(patch('point_import.load_clues',return_value={'SP1':'0027'}))
        self.enterContext(patch('chest_run.exploring',return_value=True))
        self.enterContext(patch('chest_run.position',return_value=cr.point(103,251)))
    def test_paired(self):
        box=replace(self.at.db['BX0101'],x=96,y=251)
        self.at.db[box.id]=box
        self.assertNotIn(box,cr.pool(self.at,[]))
        self.assertNotIn(box,cr.pool(self.at,[],True))
        self.assertIn(box,cr.pool(self.at,[box.id]))
        self.assertNotIn(self.m,cr.pool(self.at,[]))
        self.assertIn(self.m,cr.pool(self.at,[],True))
        self.assertNotIn(self.at.db['LK0001'],cr.pool(self.at,[],True))
    def test_access(self):
        raw=b'id,type_id,status,layer,hint\n1,3,verified,surface,above smaller tower\n2,4,verified,surface,Only appears after a puzzle\n3,3,verified,surface,Code 1234\n4,5,verified,surface,Code 1234\n5,2,verified,surface,Defeat two guards first\n'
        self.assertEqual(json.loads(pi._access(raw)),{'SP1':'upper','SP2':'trigger','SP3':'locked','SP5':'guarded'})
    def test_preview(self):
        with patch('silver_api.launch') as act:
            for p in (dict(ids=['SP1']),dict(ids=['LK0002'],safes=True),dict(safes=1),dict(safes='false')):
                with self.assertRaises(ValueError):silver_api.prepare(self.at,'ChestRun',p)
            p=dict(ids=['SP1','BX0101'],safes=True)
            d=silver_api.process(self.at,'ChestRun',p,threading.Event(),False,None)
            self.assertEqual([d['supported'],d['safes']],[2,1])
            with self.assertRaises(PermissionError):silver_api.process(self.at,'ChestRun',dict(p,commit=True),threading.Event(),False,None)
            act.assert_not_called()
    def fake(self,c,at,m,ticket,*,before):
        before()
        d=json.loads(cr.STATE.read_text('utf8'))
        self.assertEqual(d['pending'],m.id)
        store.mark(m.id,'操作待定')
        safe_task.receipt(m,ticket,{'晶体':20,'盎司':4000})
    def test_one_budget(self):
        with patch('safe_task.run',side_effect=self.fake) as do,patch('chest_run.travel') as walk:
            cr.collect(self.c,self.at,1,['SP1','BX0101'],'ticket',safes=True)
            do.assert_called_once()
            walk.assert_not_called()
        self.assertEqual(atlas_job.outcome('chests','-','ticket'),'结束')
        d=json.loads(cr.STATE.read_text('utf8'))
        self.assertEqual((d['opened'],d['receipts']['SP1']),(['SP1'],{'晶体':20,'盎司':4000}))
    def test_interrupted_after_receipt(self):
        def broken(*a,**kw):
            self.fake(*a,**kw)
            raise Stop('simulate power loss')
        with patch('safe_task.run',side_effect=broken) as do:
            with self.assertRaises(Stop):cr.collect(self.c,self.at,1,['SP1'],'old',safes=True)
            cr.collect(self.c,self.at,1,['SP1'],'new',safes=True)
            do.assert_called_once()
        self.assertEqual(atlas_job.outcome('chests','-','new'),'结束')
    def test_pending_prevents_mode_switch(self):
        def fail(c,at,m,ticket,*,before):
            before()
            store.mark(m.id,'待核验')
            raise Stop('interrupted')
        with patch('safe_task.run',side_effect=fail),patch('chest_run.travel') as walk:
            with self.assertRaises(Stop):cr.collect(self.c,self.at,1,['SP1'],'t',safes=True)
            for t in ('a','b'):
                with self.assertRaises(Stop):cr.collect(self.c,self.at,1,['BX0101'],t)
                self.assertEqual(atlas_job.outcome('chests','-',t,Stop()),'待核验')
            walk.assert_not_called()
    def test_no_prompt(self):
        with patch('safe_task.run',return_value='未交互'):
            cr.collect(self.c,self.at,1,['SP1'],'r',safes=True)
        self.assertEqual(atlas_job.outcome('chests','-','r'),'目标未达')
        self.assertEqual(store.progress()['SP1'],'受阻')
    def test_foreign_receipt(self):
        d=cr.resume_report(self.at,1,['SP1'],'x',True)
        d['pending']='SP1'
        store.mark('SP1','操作待定')
        safe_task.receipt(self.m,'unrelated',{'晶体':20,'盎司':4000})
        with self.assertRaises(Stop):cr.settle_safe(self.m,d)
        self.assertFalse(d['opened'])
