import json,unittest,threading,time,http.client,contextlib,tempfile,io
from pathlib import Path
from unittest.mock import patch,MagicMock
from silver_api import Asst,process,TASKS
from silver_http import Service
from client import Stop
from test_map_fixture import MapCase
from growth import decide,counts,classify,craft_one,CLAW,fraction,experience
from game_tasks import fight,daily
from vision import Page,Word

class API(MapCase):
    def setUp(self):
        super().setUp()
        import party_plan
        self.enterContext(patch.object(party_plan,'DEFAULT',{n:10 for n in party_plan.BOOK}))
        self.enterContext(patch('silver_api.game',return_value=MagicMock(state='absent')))

    def test_python(self):
        a=Asst()
        i=a.append_task('Map',dict(query='BX0104'))
        self.assertTrue(a.set_task_params(i,dict(kind='密码',layer='全部',limit=1)))
        j=a.append_task('Team',dict(mode='双队不重复'))
        self.assertTrue(a.start())
        self.assertTrue(a.wait(10))
        self.assertFalse(a.running())
        self.assertFalse(a.start())
        self.assertEqual(a.result(i)['result']['total'],1)
        self.assertEqual(len(a.result(j)['result']['teams']),2)
        self.assertFalse(a.set_task_params(i,{}))
    def test_validate(self):
        a=Asst()
        for k,p in [('Shell',{}),('Team',{'levels':{'厄什栗':-1}}),('Map',{'limit':True}),('Map',{'x':12}),('Train',{'max_level':True}),('Walk',{'id':'../../x'}),('Claim',{'commit':1}),('Inspect',{'task':'bad'}),('Fight',{'keys':['Q']}),('Chest',{'id':'GT0001'})]:
            with self.assertRaises((Stop,ValueError)):a.append_task(k,p)
    def test_no_input(self):
        a=Asst()
        with patch('silver_api.launch') as start:
            for k in ('Walk','Chest','Liquid','SelectBook','Train','Claim','Daily','Fight','Inspect'):
                p={'id':'BX0104'} if k in ('Walk','Chest','Liquid') else {'character':'厄什栗','max_level':41} if k=='Train' else {}
                i=a.append_task(k,p)
                self.assertTrue(a.start())
                self.assertTrue(a.wait(3))
                self.assertTrue(a.result(i)['result']['preview'])
            i=a.append_task('Claim',dict(commit=True))
            j=a.append_task('Status')
            a.start()
            self.assertTrue(a.wait(3))
            self.assertEqual(a.result(i)['state'],'failed')
            self.assertEqual(a.result(j)['state'],'cancelled')
            start.assert_not_called()
    def test_cancel(self):
        a=Asst()
        started=threading.Event()
        def wait(at,k,p,stop,control,notify):
            started.set()
            stop.wait(2)
        with patch('silver_api.process',side_effect=wait):
            i=a.append_task('Status')
            j=a.append_task('Status')
            a.start()
            started.wait(2)
            self.assertFalse(a.start())
            a.stop()
            a.wait(3)
            for n in (i,j):self.assertEqual(a.result(n)['state'],'cancelled')
    def test_http(self):
        with tempfile.TemporaryDirectory() as tmp,patch('silver_http.INFO',Path(tmp)/'local.json'):
            with patch('silver_http.Instance'),Service() as s:
                data=json.loads((Path(tmp)/'local.json').read_text('utf8'))
                def send(path,body=None,headers=None):
                    h=http.client.HTTPConnection('127.0.0.1',s.http.server_port,timeout=5)
                    head={'Content-Type':'application/json','Authorization':'Bearer '+data['token']}
                    head.update(headers or {})
                    h.request('GET' if body is None else 'POST','/v1/'+path,None if body is None else json.dumps(body),head)
                    resp=h.getresponse()
                    result=json.loads(resp.read())
                    h.close()
                    return resp.status,result
                self.assertEqual(send('status',headers={'Authorization':'bad'})[0],401)
                self.assertEqual(send('status',headers={'Origin':'https://example.com'})[0],403)
                self.assertEqual(send('status',headers={'Host':'unknown'})[0],403)
                self.assertEqual(send('tasks',{'task':'Fight','params':{'commit':True}})[0],403)
                self.assertEqual(send('tasks',{'task':'Execute'})[0],400)
                self.assertEqual(send('tasks',{'task':'Team','params':{'mode':'日常清怪'}})[0],201)
                self.assertEqual(send('tasks',{'task':'Puzzle','params':{'id':'LK0001'}})[0],201)
                self.assertEqual(send('tasks',{'task':'Puzzle','params':{'id':'LK0001','commit':True}})[0],403)
                self.assertTrue(send('start',{})[1]['started'])
                s.http.assistant.wait(2)
                self.assertEqual(send('tasks/1')[1]['state'],'done')
                self.assertEqual(send('tasks/2')[1]['result']['puzzle']['code'],'0027')
                self.assertEqual(send('status')[0],200)
                self.assertTrue(send('stop',{})[1]['stopped'])
            self.assertFalse((Path(tmp)/'local.json').exists())
    def test_cli(self):
        from api_cli import main
        output=io.StringIO()
        args=['api_cli.py','run','Map','--params','{"layer":"全部","kind":"宝箱","limit":1}']
        with patch('sys.argv',args),contextlib.redirect_stdout(output):
            self.assertEqual(main(),0)
        result=json.loads(output.getvalue())['result']
        self.assertEqual(result['total'],10)
        self.assertEqual(len(result['points']),1)
class Driver(unittest.TestCase):
    def setUp(self):
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('growth.DATA',folder))
    def test_plan(self):
        self.assertEqual(decide('厄什栗',40,40,41,(2,11,1)),'claw')
        self.assertEqual(decide('厄什栗',40,40,41,(2,11,5)),'fluid')
        self.assertEqual(decide('厄什栗',40,40,41,(4,11,5)),'promote')
        self.assertEqual(decide('厄什栗',40,50,41),'experience')
        self.assertEqual(decide('厄什栗',41,50,41),'done')
        self.assertEqual(decide('摩戈',40,40,41),'unknown_cap')
        self.assertIsNone(fraction('/5',5))
        self.assertIsNone(fraction('1/3',5))
    def test_wrong_recipe(self):
        p=Page([Word('材料合成',170,60),Word('所需材料',1202,675),Word('护卫的心得',1200,175),Word('合成数量：1',1200,850)])
        self.assertEqual(classify(p),'synthesis')
        c=MagicMock()
        self.assertRaises(Stop,craft_one,c,None,p)
        c.press_ui.assert_not_called()
    def test_stops_in_combat(self):
        c=MagicMock()
        with patch('game_tasks.exploring',return_value=True):self.assertRaises(Stop,fight,c)
        c.tap.assert_not_called()
        c.button.assert_not_called()
    def test_daily(self):
        c=MagicMock()
        c.open_list.return_value=None,Page([])
        with patch('game_tasks.points',return_value=130),patch('game_tasks.red_tiers',return_value=[]):
            daily(c,True)
            c.claim_available.assert_not_called()
    def test_unknown(self):
        with self.assertRaises(Stop):classify(Page([Word('购买',11,86)]))
        self.assertEqual(classify(Page([])),'unknown')

    def test_counts_agree_with_deficit_color(self):
        import numpy as np
        a=np.zeros((1080,1920,3),np.uint8)
        a[861:884,1419:1460,2]=240
        a[861:884,1650:1691,2]=240
        with patch('vision.engine') as engine:
            engine.text_recognizer.side_effect=[([(v,.99)]*6,) for v in ('2/4','11/10','1/5')]*2
            self.assertEqual(counts(a),(2,11,1))
            a[857:890,1640:1700]=0
            self.assertRaises(Stop,counts,a)
    def test_wrong_character(self):
        from growth import reselect
        c=MagicMock()
        with patch('growth.observe',return_value=(None,None,'role')),patch('growth.selected',return_value=(None,None,('摩戈',40,40))):
            self.assertRaises(Stop,reselect,c,'厄什栗')
        c.press_ui.assert_not_called()
    def test_street_encounter_requires_bar_active_counter_and_controls(self):
        import numpy as np
        import game_tasks as t
        img=np.zeros((1080,1920,3),np.uint8)
        self.assertFalse(t.street_encounter(img))
        img[334:342,890:1040]=224
        self.assertTrue(t.pale_bar(img))
        for title,controls,ok in [('击败所有敌人：0/5',['简化模式','闪避'],True),
                                  ('击败所有敌人：5/5',['简化模式','闪避'],False),
                                  ('击败所有敌人：0/50',['简化模式','闪避'],False),
                                  ('击败所有敌人：2/5',['闪避'],False),
                                  ('击败所有敌人：1/5',['锁定','化解','复活'],False)]:
            with patch.object(t,'words',side_effect=[[Word(title,30,270)],[Word(s,1600,500) for s in controls]]):
                self.assertEqual(t.street_encounter(img),ok)
        img[334:342,890:1040]=179
        self.assertFalse(t.pale_bar(img))

    def test_street_rounds_wait_for_hud_and_stop_on_new_enemy_group(self):
        import game_tasks as t
        c=MagicMock()
        with patch.object(t,'exploring',return_value=False),patch.object(t,'street_counter',
                side_effect=[1,None,2,0]),patch('ash_flow.attack') as attack:
            self.assertIn('目标变化',t.street_rounds(c,8))
            self.assertEqual(attack.call_count,2)
        with patch.object(t,'exploring',return_value=True),patch('ash_flow.attack') as attack:
            self.assertIn('恢复探索',t.street_rounds(c,8))
            attack.assert_not_called()

    def test_battle_release(self):
        c=MagicMock()
        c.hold.side_effect=Stop('F9')
        with patch('game_tasks.exploring',return_value=False),patch('game_tasks.hp_bar',return_value=True),patch('game_tasks.combat_hud',return_value=True):
            self.assertRaises(Stop,fight,c)
        self.assertEqual(c.button.call_args_list[-1].args,('L',False))

    def test_travel(self):
        from growth import travel_prompt,trial_map
        items=[Word('提示',960,415),Word('是否快速移动到距离最近的思维图钉处并追踪目标？',954,530)]
        self.assertTrue(travel_prompt(Page(items)))
        self.assertFalse(travel_prompt(Page(items+[Word('消耗',514,466)])))
        items=[Word('燃烧实验',1483,63),Word('可获得奖励：',1444,773),Word('追踪',1754,989)]
        self.assertTrue(trial_map(Page(items+[Word('消耗精力：晚.30',1625,922)])))
        self.assertFalse(trial_map(Page(items+[Word('消耗精力：晚.130',1625,922)])))
        self.assertFalse(trial_map(Page(items+[Word('消耗精力：晚.30',1625,922),Word('多倍',755,33)])))

    def test_entry_limits(self):
        from growth import entry,challenge
        labels=[Word('燃烧实验·三阶',1538,122),Word('奖励预览',1507,786),Word('进入历练',1670,989)]
        ok=labels+[Word('227/240+',1690,64),Word('消耗：露.30',1670,932)]
        self.assertEqual(entry(Page(ok))[1],227)
        for energy,cost in [('27/240+','消耗：30'),('220/240','消耗：60'),('2/4','消耗：30'),('227/240','消耗：130')]:
            self.assertRaises(Stop,entry,Page(labels+[Word(energy,1690,64),Word(cost,1670,932)]))
        c=MagicMock()
        self.assertRaises(Stop,challenge,c,None,Page(ok),print,'厄什栗',41,{'submitted':True})
        c.press_ui.assert_not_called()

    def test_post_battle_never_pays_twice(self):
        from growth import reconcile
        run={'submitted':True}
        c=MagicMock()
        with patch('growth.reselect',return_value=(None,None,40,40)),patch('growth.cost_screen',return_value=(None,None,(5,11,1))),patch('growth.promote') as pay:
            self.assertRaisesRegex(Stop,'爪牙缺 4',reconcile,c,lambda _:None,'厄什栗',41,run)
            self.assertTrue(run['settled'])
            self.assertRaises(Stop,reconcile,c,lambda _:None,'厄什栗',41,run)
            pay.assert_not_called()
            c.tap.assert_not_called()
    def test_wrong_cost(self):
        from growth import promote
        c=MagicMock()
        p=Page([Word('40/40',1400,233),Word('40/50',1810,234),Word('消耗50,000',1640,922)])
        self.assertRaises(Stop,promote,c,None,p,(4,11,5))
        c.press_ui.assert_not_called()
