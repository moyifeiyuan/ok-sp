"""Collection accounting and delegation on synthetic data, no game window."""
from dataclasses import replace
from unittest.mock import Mock, patch
import threading

import atlas_store as store
import chest_run as ch
import collection
import collect_view
import numpy as np
import oksp_chest
import silver_api
from client import Stop
from test_map_fixture import MapCase


class CollectionTests(MapCase):
    def setUp(self):
        super().setUp()
        self.box = self.at.db['BX0101']
        self.at.db['PK1'] = replace(self.box,id='PK1',item='sp_17',name='遗失包裹',uncertain=True)
        self.at.db['ST1'] = replace(self.box,id='ST1',item='sp_121',name='商店',uncertain=True)
        self.cancel = threading.Event()

    def call(self,p,control=False):
        return silver_api.process(self.at,'CollectAll',p,self.cancel,control,lambda msg:None)

    def test_inventory_distinguishes_marks_and_evidence(self):
        store.mark('BX0101','已确认')
        store.mark('PK1','已确认')
        store.mark('BX0102','到附近')
        store.mark('BX0103','受阻')
        store.write_json(self.world/'开箱记录.json',{'BX0101':{'证据':'回执','盎司':50,'晶体':1}})
        with patch('silver_api.launch') as go:
            d = self.call({})
            go.assert_not_called()
        self.assertEqual((d['reward_confirmed'], d['completed']), (1,2))
        self.assertFalse(d['all_marked'])
        self.assertNotIn('商店',d['categories'])
        self.assertEqual(d['categories']['遗失包裹']['marked'],1)
        self.assertEqual(d['statuses']['blocked'],1)
        self.assertEqual(d['remaining']+d['completed'],d['tracked'])
        self.assertEqual(sum(v['total'] for v in d['zones'].values()),d['tracked'])
        self.assertEqual(len(self.at.around(0,0,kind='收集',layer='全部')),d['tracked'])
        self.assertEqual([m.id for m in self.at.around(0,0,kind='遗失包裹')],['PK1'])
        self.assertNotIn('PK1',[r['id'] for r in d['automatic']])

    def test_read_only_and_malformed_params(self):
        for p in [{'ids':['PK1']},{'count':True},{'safes':1},{'count':0},{'count':294},{'commit':1}]:
            with self.assertRaises(ValueError):
                self.call(p)
        with self.assertRaises(PermissionError):
            self.call(dict(commit=True))

    def test_block_prior_transactions_before_launch_or_queueing(self):
        for file, value in [('宝箱巡查',dict(pending='BX0101')),('宝箱巡查',dict(uncertain=['BX0101'])),
                            ('锁箱任务',dict(target='BX0101',phase='转盘')),('开箱记录',{'BX0101':{'晶体':1}})]:
            path = self.world/(file+'.json')
            store.write_json(path,value)
            before = path.read_bytes()
            with patch('silver_api.launch') as go:
                d = self.call(dict(commit=True),True)
                self.assertEqual(d['stage'],'待核验')
                self.assertFalse(d['goal_met'])
                self.assertFalse(d['collection']['can_start'])
                go.assert_not_called()
            self.assertEqual(path.read_bytes(),before)
            path.unlink()

    def test_blocker_created_between_preview_and_execution(self):
        self.assertTrue(self.call({})['can_start'])
        store.mark('BX0102','操作待定')
        c = Mock()
        with self.assertRaises(Stop):
            collection.run(c,self.at,1,False,'test')
        c.begin.assert_not_called()
        c.tap.assert_not_called()
        self.assertFalse(ch.STATE.exists())

    def test_automatic_filter_rejects_blocked_and_gate(self):
        self.at.db['GT0001'] = replace(self.at.db['GT0001'],x=self.box.x+9,y=self.box.y)
        info = self.call({})
        self.assertTrue(any(m.get('check_first')=='GT0001' for m in info['check_first']))
        self.assertEqual(collection.options(self.at,[self.box],{}),[])
        self.assertEqual(collection.options(self.at,[self.box],{'GT0001':'已确认'}),[self.box])
        self.assertFalse(collection.options(self.at,[self.box],{'GT0001':'已确认',self.box.id:'受阻'}))

    def test_different_incomplete_run_is_not_replaced(self):
        old = ch.resume_report(self.at,1,[self.box.id],'old')
        old.update(phase='寻路',target=self.box.id)
        store.write_json(ch.STATE,old)
        before = ch.STATE.read_bytes()
        with patch('silver_api.launch') as launch:
            d = self.call(dict(count=1,commit=True),True)
            self.assertEqual(d['stage'],'目标未达')
            launch.assert_not_called()
        self.assertEqual(before,ch.STATE.read_bytes())

    def test_same_task_resumes_and_receipt_gates_a_second_target(self):
        c = Mock()
        d = ch.resume_report(self.at,2,[],'old',False,all_mode=True)
        d.update(phase='寻路',target=self.box.id)
        store.write_json(ch.STATE,d)
        f = ch.point(288,204)
        def verify(c,m,f,report):
            self.assertEqual(m.id,self.box.id)
            self.assertEqual(report['ticket'],'new')
            report['pending'] = m.id
            store.mark(m.id,'操作待定')
            ch.save_evidence(m,report,{'晶体':5,'盎司':100})
            store.mark('PK1','待核验')
        with patch.object(ch,'exploring',return_value=True), patch.object(ch,'resume_position',return_value=f), \
                patch.object(ch,'position',return_value=f), patch.object(ch,'travel',return_value=f) as walk, \
                patch.object(ch,'verify_chest',side_effect=verify):
            with self.assertRaisesRegex(Stop,'PK1'):
                collection.run(c,self.at,2,False,'new')
            walk.assert_called_once()
        self.assertEqual(collection.load('宝箱巡查')['opened'],[self.box.id])
        self.assertEqual(self.call({})['reward_confirmed'],1)

    def test_one_batch_is_not_full_completion(self):
        store.write_json(silver_api.STATE,dict(ticket='new',stage='结束',result='一批'))
        proof = {'晶体':5, '盎司':100}
        store.write_json(ch.STATE,dict(ticket='new',phase='达到目标',goal=1,opened=[self.box.id],
                                      receipt_tickets={self.box.id:'new'},receipts={self.box.id:proof},all_mode=True))
        store.write_json(self.world/'开箱记录.json',{self.box.id:dict(证据='回执',ticket='new',**proof)})
        store.mark(self.box.id,'已确认')
        with patch('silver_api.launch',return_value=('new',Mock())) as launch, \
                patch('silver_api.win32event.WaitForSingleObject',return_value=0):
            d = self.call(dict(count=1,commit=True),True)
        launch.assert_called_once_with('collect','',[1,False])
        self.assertTrue(d['batch_complete'])
        self.assertFalse(d['goal_met'])
        self.assertEqual(d['stage'],'目标未达')

    def test_ui_collection_view_never_controls_game(self):
        self.prepare_ui()
        import atlas_ui
        r = atlas_ui.tk.Tk()
        r.withdraw()
        try:
            app = atlas_ui.App(r)
            with patch('atlas_ui.launch') as launch:
                app.collection_view()
                self.assertEqual(app.kind.get(),'收集')
                launch.assert_not_called()
                with patch.object(app,'poll'):
                    app.run('collect')
                launch.assert_called_once_with('collect','',[3,False])
        finally:
            r.destroy()

    def test_observed_search_is_not_the_nearest_box(self):
        a = np.zeros((1080,1920,3),np.uint8)
        b = a.copy()
        b[9,9] = 11
        f = ch.Fix(self.box.x, self.box.y, 0., 1.37, 32, .4)
        finding = oksp_chest.Prompt('other','F','翻找')
        with patch.object(oksp_chest,'read_prompt',return_value=finding) as read:
            self.assertIsNone(collect_view.inspect_pair(a,a.copy()))
            read.assert_not_called()
            name = collect_view.inspect_pair(a,b)
            self.assertEqual(name,'翻找')
            data = collect_view.report(self.at,f,dict(color='plain'),name)
            self.assertIn(self.box.id,data['nearby_ids'])
            self.assertFalse(data['collected'] or data['interacted'])
            self.assertIsNone(collect_view.report(self.at,replace(f,count=4),dict(color='plain'),name))
            for other in [oksp_chest.Prompt('other','G','翻找'),oksp_chest.Prompt('other','F','购买'),
                          oksp_chest.Prompt('open','F','开启宝箱'),oksp_chest.Prompt()]:
                read.side_effect = [finding,other]
                self.assertIsNone(collect_view.inspect_pair(a,b))
        self.assertFalse(store.progress())

    def test_wrong_or_unlinked_batch_is_not_success(self):
        store.mark(self.box.id,'已确认')
        proof = {'晶体':5,'盎司':100}
        log = {self.box.id:dict(证据='回执',ticket='new',**proof)}
        store.write_json(self.world/'开箱记录.json',log)
        d = dict(all_mode=True,goal=1,opened=[self.box.id],receipt_tickets={self.box.id:'new'},receipts={self.box.id:proof})
        self.assertTrue(collection.verified_batch(d,1))
        for update in [dict(goal=2),dict(all_mode=False),dict(opened=[]),dict(receipts={}),dict(receipt_tickets={self.box.id:'old'}),
                       dict(receipts={self.box.id:{'晶体':5,'盎司':80}})]:
            self.assertFalse(collection.verified_batch({**d,**update},1))

    def test_unlinked_mark_does_not_clear_a_pending_action(self):
        store.mark(self.box.id,'已确认')
        store.write_json(ch.STATE,dict(phase='核对奖励',pending=self.box.id,ticket='new'))
        for row in [{},dict(证据='回执',ticket='new',晶体=5),dict(证据='回执',ticket='old',晶体=5,盎司=100)]:
            store.write_json(self.world/'开箱记录.json',{self.box.id:row})
            self.assertEqual(self.call({})['pending'],[self.box.id])

    def test_second_pending_record_appearing_during_walk_blocks_tap(self):
        c=Mock()
        d=ch.resume_report(self.at,1,[],'old',False,all_mode=True)
        with patch.object(ch,'opening',return_value=True):
            store.mark('PK1','操作待定')
            with self.assertRaisesRegex(Stop,'PK1'):
                ch.verify_chest(c,self.box,Mock(),d)
        c.tap.assert_not_called()
        self.assertFalse(d.get('pending'))
