"""Bind an electric-grid event to the reward object, without promoting map pins."""
import hashlib,json,math
from functools import lru_cache
import atlas_store as st
import grid_scout
import chest_run as ch
from client import Stop
from growth import ensure

FILE='grid-chains-v1.json'
DIGEST='263bfcc7a7e0510115cbb522e8dc1652efb21f10540331e192dfb370420ad80e'


@lru_cache(maxsize=1)
def _read(path,key,rev,layout,digest):
    if path.resolve()!=path or not path.is_file() or not 0<key[0]<16384:return {}
    with path.open('rb') as fp:raw=fp.read(16385)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    doc=json.loads(raw)
    if doc['revision']!=rev or doc['layout']!=layout:return {}
    return doc['grids']


def table():
    try:
        path=st.BASE/FILE
        s=path.stat()
        return _read(path,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,grid_scout._INDEX,DIGEST)
    except (OSError,RuntimeError,ValueError,TypeError,KeyError):return {}


def binding(at,m):
    if not m or m.item!='explore_grid' or not m.walkable or at.db.get(m.id)!=m:return
    row=table().get(m.id)
    if not row:return
    instance,record,box,x,y,z=row
    layout=grid_scout.layout(m)
    b=at.db.get(box)
    if not (layout and layout['instance']==instance and b and b.item=='Chest_Medium'
            and b.zone==m.zone and b.floor==m.floor and b.unlock_marker is True
            and [b.x,b.y,b.z]==[x,y,z] and b.dist(m.x,m.y)<1.5):return
    frame=layout['points']['chest_frame']
    if b.dist(*frame[:2])>1.4 or abs(frame[2]-z)>150:return
    if any(q.id!=b.id and q.kind=='宝箱' and q.floor==b.floor and q.dist(x,y)<1.5
           for q in at.db.values()):return
    return b,layout,record


def describe(at,m,done):
    result=binding(at,m)
    if not result:return
    b,layout,record=result
    state=done.get(b.id,'')
    if state in ('待核验','操作待定'):next_step='review_receipt'
    elif state=='已确认':next_step='audit_reward'
    elif done.get(m.id)=='已确认':next_step='check_open_prompt'
    else:next_step='find_core'
    return dict(grid=m.id,chest=b.id,instance=layout['instance'],record=record,
                events=['core_seated','light_on','shield_off','open_prompt','reward'],
                next_step=next_step,grid_state=done.get(m.id,''),chest_state=state,
                auto_open=False,verified=False)


def catalog(at,done):
    rows=[describe(at,at.db.get(k),done) for k in sorted(table())]
    return [r for r in rows if r]


def guidance(at,m,done):
    result=describe(at,m,done)
    if result is None:return
    import grid_carry
    layout=grid_scout.layout(m)
    result['carry']=grid_carry.plans(layout,ch.paths.failed())
    if result['carry']:
        result['carry'].update(columns=['player_x','player_y','ground_z','core_x','core_y','core_z'],
                               mode='固定朝向预演，持物高度和距离待实测',can_start=False)
    return result


def audit(at,m,cancel):
    import collection
    pair=binding(at,m)
    ensure(pair,'缺少同版电网与宝箱关联')
    box,layout,record=pair
    done=st.progress()
    chain=describe(at,m,done)
    receipt=collection.load('开箱记录').get(box.id)
    data=dict(chain=chain,stage='待核验',read_only=True,inputs=0,verified=False,reward={},
              result='未找到同时完成的机关记录与独立开箱凭据')
    if (done.get(box.id)!='已确认' or done.get(m.id)!='已确认' or not collection.reward(receipt)
            or not receipt.get('ticket') or receipt.get('证据')!='双帧奖励回执'):return data
    review=ch.audit(box,cancel)
    data.update(frames=review['frames'],quantity_frames=review['quantity_frames'])
    if not (review['linked'] and review['recorded'] and review['stage']=='结束'
            and review.get('id')==box.id and review['reward']==collection.reward(receipt)):return data
    # A read-only chest marker isn't eligible for the ordinary opener. Check the
    # archived prompt independently, never lend it ordinary collection rights.
    frames=ch.receipt_frames(box,receipt['ticket'])
    if not frames or len(frames)!=review['frames']:return data
    from grid_signal import prompt
    if any(prompt(frames[-1],scale) for scale in (1.6,2.3)):return data
    if (cancel.is_set() or pair!=binding(at,m) or collection.load('开箱记录').get(box.id)!=receipt
            or st.progress()!=done):raise Stop('复核期间状态发生变化')
    return dict(data,stage='结束',verified=True,reward=review['reward'],
                result='机关与箱子关联匹配，独立奖励回放通过。未重放操作过程或修改进度')
