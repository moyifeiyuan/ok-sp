"""Offline JSON-only material overlay. The map, source tables and generated rows stay local."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

import atlas_store as store
import map_fetch as maps
from point_import import MAP_REV

SOURCE = 'https://github.com/alt3ri/SilverPalace_Data/tree/4d0e8c8915aa4e571c1daaea369494e05bf82687'
FILENAME = 'materials-v1.json'
DIGEST = '700d2de28cbffc8523307583e67327dd8dac3c9fbc03ed9f0b378f493afd8735'
KINDS = ('采集物','突破材料','金枝槲寄生','可回收白砂','短效电激核心','小罐螺')
HASHES = {
    'c_interactingactortypetable': 'd16dfd7c4dfa9beca4c65dae4463683c8338ccfb55229c830ab459a14cd442f7',
    'c_interactingobjectentrytable': '5883d79efe5d2c942570fb4c7f5cbd81c83f4bfe69e234cb7514827f67b5da4d',
    'c_interactingobjecttypetable': '51565802bd9594846ed5bba2888b265cbbefffaf95927f0ca93532928233f7f4',
    'c_itemuitable': '2ce1e91e547afb6e43e7718cab1489bcaf9bba44d9eebc335accfa8e49a23fb9',
    'c_maplandmark': '5bce291e0daf84634607a4a9efe9bdfcf9f51a5f83cb7159c97e505a9b9494ec',
    'c_mapregioninfo_sp': '04f6b60bf4a13b9f31819b6a11b03844adb063671a469a3450a15e20be81c8e2',
    'c_maptable': '826b42cb3fbd8f71964c9a019037194fb2b11aa2fd8807e36119ab8458cb4f25',
    'c_maptile_sp': '161232e815f6d7fccd8732ba80401a6df6eacfb30d2fcec7c33cb0df2e879aa2',
    'c_poiflag': '7f311944803b0565e2b05035a3d9ea1ae750e8362aeb710c58ff625edd8debff',
    'p_collectiontable': '3e332f7c990206bf85399348c89dc9ee1351dffa5d6afc512c01f877a874cb94',
    'p_droptable_system': '75a39574ca62b0dd35b5f63866780d3f36bcc5228dd3854fc3df54d73d8f7b00',
    'p_worldcollectobjtable': '2f8066651d1efa2b1c0c7ce83460546f64ddb2faf37228928bc4842b5e7eb6d5',
    'zh': '5a61346e40f3ace90251decfab4417740f1202a560693cc76cbd75f00f262659',
}


def require(test):
    if not test:
        raise ValueError('采集表、地图分区或材料校验不一致，已停止导入')


def checked(path, digest):
    require(path.is_file() and path.resolve()==path and path.stat().st_size<=4_000_000)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest)
    return json.loads(raw)


def normalized(v):
    if isinstance(v,dict):
        if list(v)==['items']:
            return normalized(v['items'])
        return {k:normalized(x) for k,x in v.items()}
    return [normalized(x) for x in v] if type(v)==list else v


def read_tables(folder):
    data = {}
    for name, digest in HASHES.items():
        path = folder / ('TextMaps' if name=='zh' else 'BinData') / (name+'.json')
        if not path.exists():
            path = folder/(name+'.json')
        raw = checked(path,digest)
        if name=='zh':
            data[name] = raw
        else:
            data[name] = {str(r['ID']):normalized(r) for r in raw}
            require(len(data[name])==len(raw))
    return data


def verify_geometry(meta, data):
    grid = maps._grid(data['c_maptable'],data['c_maptile_sp'])
    require(all(meta[k]==v for k,v in grid.items()))
    require(list(maps._markers(meta,data))==meta['points'])


def fixed(data, template):
    entry = data['c_interactingobjectentrytable'].get(str(template.get('UUID')), {})
    actor = data['c_interactingactortypetable'].get(str(entry.get('InteractingActorTypeID')), {})
    model = actor.get('TargetActorPath','').rsplit('/',1)[-1]
    if not model.startswith('BP_InteractableActorCollectableNormal_'):
        return
    if str(entry.get('StateLoaderTypeID')) not in data['c_interactingobjecttypetable']:
        return
    ids = template.get('DropID')
    if type(ids)!=list or len(ids)!=1:
        return
    drop = data['p_droptable_system'].get(str(ids[0]),{})
    rows = drop.get('FixedDrop')
    if drop.get('SubDrops') or type(rows)!=list or len(rows)!=1 or not re.fullmatch(r'[1-9][0-9]*=[1-9][0-9]*',rows[0]):
        return
    item, qty = rows[0].split('=')
    label = data['c_itemuitable'][item]['Name']
    return data['zh'][str(label)], int(qty)


def build(meta, data):
    verify_geometry(meta,data)
    tiles = meta['tiles']
    top, left = min(t['row'] for t in tiles), min(t['col'] for t in tiles)
    cells = {(t['row']-top,t['col']-left):t['id'] for t in tiles}
    entries = {}
    for k,t in data['p_collectiontable'].items():
        entries[k] = fixed(data,t)
    rows = []
    for key, row in sorted(data['p_worldcollectobjtable'].items()):
        region = data['c_mapregioninfo_sp'].get(str(row['BlockID']))
        result = entries.get(str(row['TemplateID']))
        if not region or not result or row.get('CollectUnlockType') or row.get('UnlockParam'):
            continue
        x,y = maps.world_to_map(meta,row['PosX'],row['PosY'])
        z = row['PosZ']
        cell = math.floor(y/meta['tile_size']), math.floor(x/meta['tile_size'])
        require(cells.get(cell) in region['TileIDList'] and math.isfinite(z))
        name,qty = result
        rows.append(['MT'+key,name,qty,round(x,4),round(y,4),z])
    return rows


def encode(rows):
    return json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode('utf8')


def install(folder):
    require(maps.REV==MAP_REV)
    rows = build(maps.load_map(),read_tables(Path(folder).absolute()))
    require(hashlib.sha256(encode(rows)).hexdigest()==DIGEST)
    dest = maps.BASE/FILENAME
    if dest.exists():
        checked(dest,DIGEST)
    else:
        with dest.open('xb') as stream:
            stream.write(encode(rows))
    return dict(Counter(row[1] for row in rows))


def reason(row, rows):
    key, name, qty, x, y, z = row
    if name not in KINDS[2:] or qty!=1:
        return '普通采集物，仅供查图'
    if key=='MT1104002':
        return '同点现场记录存疑，仅供查图'
    refs = sorted((math.hypot(p[3]-x,p[4]-y),p[5]) for p in rows if p[1]!=name)[:5]
    if not refs or z>median(v for _,v in refs)+800:
        return '疑似较高楼层，仅供查图'
    return ''


def overlay(at):
    if hasattr(at,'_materials'):
        return at._materials
    points = {}
    path = maps.BASE/FILENAME
    if at.available and at.layers['surface'][3]==maps.BASE/'assets/map.png' and maps.REV==MAP_REV and path.is_file():
        rows = checked(path,DIGEST)
        for row in rows:
            key, name, qty, x, y, z = row
            why = reason(row,rows)
            note = (why or '可后台走近，实际拾取须单独核对')+'。跨服静态表，单次表中数量 '+str(qty)+'，请注意楼层。'
            points[key] = store.Point(key,'material',name,'材料',x,y,z,'surface',note,'',bool(why),'',0,'')
    at._materials = points
    return points


def matches(m,kind):
    return kind in ('采集物',m.name) or kind=='突破材料' and m.name in KINDS[2:]


def catalog(at):
    points = overlay(at)
    return dict(total=len(points), by_name=dict(Counter(m.name for m in points.values())),
                breakthrough=sum(m.name in KINDS[2:] for m in points.values()),
                candidates=sum(not m.uncertain for m in points.values()), source=SOURCE)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    print(install(parser.parse_args().directory))
