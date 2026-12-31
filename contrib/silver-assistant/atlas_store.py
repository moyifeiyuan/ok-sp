"""Local, revision-scoped map and user-selected walking destinations."""
import json,math,re,os,tempfile
from dataclasses import dataclass,asdict
from pathlib import Path
from map_fetch import BASE,REV,SOURCE
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'探索存档'
WORLD=DATA/'地图'/REV
CHESTS={'chest_white','Chest_Medium','chest_gold','chest_safe','chest_sky','chest_festive'}
PUZZLES={'explore_'+s for s in ('grid','doorlock','scene','restart','repair','cell','wallgame','calibrate')}
SIMPLE={'chest_white','Chest_Medium','chest_gold'}
def write_json(path,obj):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    f=tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8')
    try:
        with f:json.dump(obj,f,ensure_ascii=False,indent=1,allow_nan=False)
        # Windows readers may briefly hold the previous version without delete sharing.
        import time
        for retry in range(9):
            try:
                os.replace(f.name,path)
                return
            except PermissionError:
                if retry==8:raise
                time.sleep(.01*(retry+1))
    finally:
        Path(f.name).unlink(missing_ok=True)
@dataclass(frozen=True)
class Point:
    id:str
    item:str
    name:str
    zone:str
    x:float
    y:float
    z:int|None
    floor:str
    note:str
    code:str
    uncertain:bool
    pin:str
    seq:int
    photo:str
    access:str=''
    unlock_marker:bool|None=None  # True 有解锁字段，False 表中未标明，None 未匹配资料
    @property
    def kind(self):
        if self.item=='material':return '采集物'
        if self.item in CHESTS:return '宝箱'
        if self.item in PUZZLES:return '解谜'
        if self.item=='explore_pin':return '图钉'
        return '其他'
    def dist(self,x,y):return math.hypot(x-self.x,y-self.y)
    @property
    def walkable(self):return self.floor=='surface' and not self.uncertain and self.kind in ('宝箱','解谜','图钉') and self.item not in ('chest_sky','chest_festive')
NAMES={'chest_white':'基础宝箱','Chest_Medium':'精工宝箱','chest_gold':'珍藏宝箱','chest_safe':'锁箱',
       'chest_festive':'节庆宝箱','chest_sky':'空中宝箱','explore_grid':'电网','explore_doorlock':'电门','explore_wallgame':'墙壁游戏',
       'explore_cell':'失控电胞','explore_scene':'街景','explore_calibrate':'校准','explore_restart':'重启',
       'explore_repair':'修复','explore_pin':'自选目标','landmark':'地标','poi':'兴趣点'}
# These categories are for indexing. They cannot grant movement or interaction.
EXTRAS = {
    'sp_1':'宝物线索', 'sp_6':'小型谜题', 'sp_17':'遗失包裹', 'sp_18':'邮筒',
    'sp_21':'文件与笔记', 'sp_22':'图片', 'sp_60':'旧闻', 'sp_64':'证据', 'sp_102':'街头传闻',
}


def included(m):
    return m.kind in ('宝箱','解谜') or m.item in EXTRAS or m.item == 'explore_pin' and m.id.startswith('SP')


class Atlas:
    def __init__(self):
        self.layers={'surface':('地面',6144,4096,BASE/'assets/map.png')}
        self.types=dict(NAMES)
        self.routes={}
        self.db={}
        self.available=REV!='unconfigured'
        if not self.available:return
        from map_fetch import load_map
        meta=load_map()
        if meta['rev']!=REV:raise ValueError('底图已更换，请重启助手')
        for row in meta['points']:
            key=row['id']
            if key in self.db or not re.fullmatch(r'(?:LM|POI)[0-9]{1,18}',key):raise ValueError('地标编号无效')
            x,y=row['x'],row['y']
            if not (0<=x<6144 and 0<=y<4096):raise ValueError('地标越界')
            self.db[key]=Point(key,row['item'],row['name'],str(row['map_id']),x,y,row['z'],
                    'surface','位置来自本机资料表，地标和兴趣点仅供查图。','',True,'',0,'')
        from point_import import load_points
        from safe_clues import lookup
        from dataclasses import replace
        points=load_points(meta)
        from point_import import load_clues,load_access,load_chest_hints,ACCESS_LABELS
        chests=load_chest_hints(points,REV) if points else {}
        access=load_access() if points else {}
        hints=load_clues() if points else {}
        for row in points:
            ident=row['id']
            if not re.fullmatch('SP[0-9]{1,15}',ident) or ident in self.db:raise ValueError('点位编号冲突')
            item=row['item']
            self.types.setdefault(item,row['name'])
            self.db[ident]=Point(ident,item,row['name'],row['zone'],row['x'],row['y'],None,'surface',
                 '地面参考点，未标明高度。' if not row['uncertain'] else '只供查图，未核准自动走位。','',
                 row['uncertain'],'',0,'')
            if ident in access:
                self.db[ident]=replace(self.db[ident],access=access[ident],note='点位备注提示'+ACCESS_LABELS[access[ident]]+'，需核对现场。')
            if ident in chests and item in SIMPLE:
                m=self.db[ident]
                z,marker=chests[ident]
                note=m.note if m.access or m.uncertain else '宝箱高度来自本机资料，角色楼层仍需核实。'
                note+=('有解锁条件，自动巡查跳过。' if marker else '资料未标明解锁条件，需现场确认。')
                self.db[ident]=replace(m,z=z,unlock_marker=marker,note=note)
            if ident in hints and item=='chest_safe' and not row['uncertain']:
                m=replace(self.db[ident],code=hints[ident])
                clue=lookup(m,REV)
                self.db[ident]=replace(m,note=clue['hint'] if clue else '本机点位表提供的游戏谜题提示，需核对现场。')
    def pin(self,x,y):
        if not self.available:raise ValueError('请先导入本机地图包')
        if type(x)!=int or type(y)!=int or not (0<=x<6144 and 0<=y<4096):raise ValueError('目标越界')
        key=f'PIN_{x}_{y}'
        self.db[key]=Point(key,'explore_pin','自选目标','自选',x,y,None,'surface',
            '仅向该平面坐标移动。不会触发交互，遇阻或定位异常会停下。','',False,'',0,'')
        return self.db[key]
    def resolve_walk(self,key):
        if isinstance(key,str) and key not in self.db:
            match=re.fullmatch(r'PIN_(0|[1-9][0-9]{0,3})_(0|[1-9][0-9]{0,3})',key)
            if match:return self.pin(*map(int,match.groups()))
        if not isinstance(key,str) or key not in self.db:raise ValueError('未知目标')
        return self.db[key]
    def around(self,x,y,kind='全部',zone='全部',layer='surface',hide=(),query='',route=False):
        import material_map
        if kind in material_map.KINDS:
            points=material_map.overlay(self).values()
            rows=[m for m in points if layer in ('全部',m.floor) and zone in ('全部',m.zone)
                  and material_map.matches(m,kind) and m.id not in hide
                  and query.lower() in (m.id+' '+m.name+' '+m.note).lower()]
            return sorted(rows,key=lambda m:(m.dist(x,y),m.id))
        rows=[m for m in self.db.values() if (layer in ('全部',m.floor)) and (zone in ('全部',m.zone)) and
            (kind in ('全部',m.kind,m.name) or (kind=='收集' and included(m)) or (kind=='密码' and m.code) or (kind=='普通箱' and m.item in SIMPLE)) and
            m.id not in hide and query.lower() in (m.id+' '+m.name+' '+m.zone+' '+m.note+' '+m.pin).lower()]
        return sorted(rows,key=lambda m:(m.pin or 'ZZZZ',m.seq,m.id) if route else (m.dist(x,y),m.id))
def progress():
    f=WORLD/'进度.json'
    if not f.exists():return {}
    obj=json.loads(f.read_text(encoding='utf-8-sig'))
    if not isinstance(obj,dict) or any(v not in ('已确认','待核验','到附近','受阻','操作待定') for v in obj.values()):
        raise ValueError('进度文件异常，未覆盖')
    return obj
def mark(ident,state):
    obj=progress()
    if state:obj[ident]=state
    else:obj.pop(ident,None)
    write_json(WORLD/'进度.json',obj)
def import_done(path,db):
    if Path(path).stat().st_size>4_000_000:raise ValueError('进度文件过大')
    body=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(body,dict) or body.get('__mapRev')!=REV:
        raise ValueError('进度与当前本机底图版本不匹配')
    current=progress()
    done={i:'已确认' for i in db if body.get(i) is True and current.get(i) not in ('待核验','操作待定')}
    write_json(WORLD/'进度.json',current|done)
    return len(done)
def export_done(path,db):
    write_json(path,{'__mapRev':REV,**{k:True for k,v in progress().items() if v=='已确认' and k in db}})
if __name__=='__main__':
    from collections import Counter
    at=Atlas()
    print(len(at.db),Counter(p.kind for p in at.db.values()),len(at.around(0,0,'密码',layer='全部')),Counter(p.floor for p in at.db.values()))
    print(Counter(p.zone for p in at.db.values()).most_common(23))
    print('routes',sum(map(len,at.routes.values())),sum(bool(p.pin) for p in at.db.values()))
