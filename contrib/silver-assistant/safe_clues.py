"""Small, local game-puzzle guide. Hints accompany verified local marker entries only."""
import re

REVISION='505fae79e04d85da8282cf3cec36ff92b4ae802c9eaf6e1912cb743768f338fd'
SOURCES=('https://gachaowl.com/zh/games/silver-palace/guides/safe-codes/',
         'https://gamerch.com/silverpalace/1042622?hl=zh-TW')
# Location associations are guide hints until observed in the game.
CASES={
 'SP2888':('丰草区','螺旋花园底层。对照墙面粉笔字，只取灯光照亮的数字。'),
 'SP2804':('丰草区','咖啡馆以西的二楼。查找标有 104∞98 的便条，先确认房间。'),
 'SP2471':('临河区','事务所西北的巷道。面对箱子时回看身后的墙面，保留开头的零。'),
 'SP4151':('金融区','东南侧红砖楼。核对阳台和隔壁房间书架侧面的数字。'),
}
def lookup(m,revision):
    if revision!=REVISION or m.item!='chest_safe' or not m.walkable:return
    record=CASES.get(m.id)
    if not record:return
    zone,hint=record
    if zone!=m.zone or not re.fullmatch('[0-9]{4}',m.code or ''):return
    return dict(code=m.code,hint=hint,sources=list(SOURCES),association='攻略地点匹配，须现场核实')
