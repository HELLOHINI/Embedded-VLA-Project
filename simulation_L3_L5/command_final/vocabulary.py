"""Fixed competition vocabulary. Source parser and LLM prompt share this table."""
import re
ALIASES={
 'battery':('AA 건전지','AA 전지','건전지','배터리','밧데리'),
 'eraser':('지우개',), 'wood_cube':('원목 큐브','나무 큐브','원목 블록','나무 블록','나무 블럭','원목 블럭','큐브'),
 'paper_cup':('미니 종이컵','미니컵','종이컵','컵'), 'pingpong':('탁구공','핑퐁볼','공'),
 'vita500':('비타민 음료','비타500','비타오백','병')}
CAUSES={'cap_missing':('뚜껑 없는','뚜껑이 없는','뚜껑 없어진','뚜껑이 없어진'),
 'label_missing_or_damaged':('라벨 없는','라벨이 없는','라벨 없어진','라벨이 없어진'),
 'surface_mark':('얼룩 묻은','얼룩이 묻은','물감 묻은','물감이 묻은')}
CAUSE_KIND={'cap_missing':'vita500','label_missing_or_damaged':'vita500','surface_mark':'wood_cube','dent':'pingpong','deformation':'paper_cup'}
DIRECTIONS={'left':('왼쪽','좌측','좌쪽','파란색','파랑색','파란','파랑'), 'right':('오른쪽','우측','우쪽','빨간색','빨강색','빨간','빨강')}
NORMAL=('정상품','정상인','정상','양품'); DEFECT=('결함 있는 것','결함 물체','불량품','불량인','불량','결함')
NUM={'한':1,'하나':1,'두':2,'둘':2,'세':3,'셋':3,'네':4,'넷':4,'다섯':5,'여섯':6}
BODY_CAUSE={'defect_vita500_cap':'cap_missing','defect_vita500_label':'label_missing_or_damaged','defect_wood_cube':'surface_mark','defect_pingpong':'dent','defect_paper_cup':'deformation'}
BODY_KIND={k:k for k in ALIASES}|{b:CAUSE_KIND[c] for b,c in BODY_CAUSE.items()}

def words(xs):
    return '(?:'+'|'.join(re.escape(x.replace(' ','')).replace(r'\ ',r'\s*') if ' ' not in x else r'\s*'.join(map(re.escape,x.split())) for x in sorted(xs,key=lambda x:len(x.replace(' ','')),reverse=True))+')'
# Flexible spacing even inside common compounds, while requiring complete token consumption.
def word_pattern(x):
    if x in ('종이컵','탁구공','핑퐁볼','비타500','비타오백','미니컵'):
        return {'종이컵':r'종이\s*컵','탁구공':r'탁구\s*공','핑퐁볼':r'핑퐁\s*볼','비타500':r'비타\s*500','비타오백':r'비타\s*오백','미니컵':r'미니\s*컵'}[x]
    return r'\s*'.join(map(re.escape,x.split()))
