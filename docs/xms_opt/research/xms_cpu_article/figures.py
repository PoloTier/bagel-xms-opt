#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the three offline article figures from CSV, with no plotting dependencies."""
import argparse
import csv
from pathlib import Path
from html import escape

NAVY = '#142e46'
MID = '#496376'
TEAL = '#007566'
PALE = '#e0f0ea'
GREY = '#8ca3b4'
ORANGE = '#b34c1c'
LINE = '#d7e2e5'


class Figure:
    def __init__(self,h,name):
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {h}" width="900" height="{h}" role="img">',
                    f'<title>{name}</title>',
                    '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
        self.rect(0,0,900,h,'#f7f9fa',8)

    def rect(self,x,y,w,h,color,rx=0):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{rx}"/>')

    def label(self,x,y,s,size=17,c=NAVY,anchor='start',bold=400):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}" fill="{c}">{escape(s)}</text>')

    def dot(self,x,y,r,color,stroke='none'):
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="2.5"/>')

    def line(self,x,y,xx,yy,color=LINE,w=1,dash=''):
        self.svg.append(f'<path d="M{x} {y} L{xx} {yy}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')

    def write(self,out,name):
        (out/(name+'.svg')).write_text('\n'.join(self.svg+['</g>','</svg>','']),encoding='utf-8')


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stages(tables,out):
    a = {r['stage']:r for r in load(tables/'teams/totals.csv')}
    keys = ['z_s','pt_s','lam_s','pass3_s','yrs_s','integrals_s','rest']
    labels = ['Z 响应','PT2 求解','Λ 求解','Pass 3','Yrs 收缩','导数积分','其余阶段']
    a['rest'] = {k:float(a['time_s'][k])-sum(float(a[i][k]) for i in keys[:-1]) for k in 'AC'}
    d = Figure(362,'14 个配置各阶段基线与优化时间，单位秒')
    d.label(22,33,'墙钟时间  /  秒',17,MID,bold=700)
    for x,c,t in [(501,GREY,'基线'),(611,TEAL,'优化')]:
        d.rect(x,20,18,12,c,2)
        d.label(x+25,33,t,16)
    d.label(867,33,'节省秒数',16,MID,'end')
    d.line(22,48,878,48)
    for i,(k,name) in enumerate(zip(keys,labels)):
        y=76+i*41
        left,right=[float(a[k][key]) for key in 'AC']
        d.label(22,y+6,name,17,NAVY)
        d.rect(144,y-13,1.49*left,12,GREY,2)
        d.rect(144,y+2,1.49*right,12,TEAL,2)
        d.label(157+1.49*left,y-1,f'{left:.1f}',14,MID)
        d.label(157+1.49*right,y+15,f'{right:.1f}',14,TEAL)
        d.label(867,y+6,f'{left-right:.1f}',18,NAVY,'end',700)
    d.line(144,55,144,342,GREY)
    d.write(out,'stages')


def triangle(out):
    d=Figure(250,'4 个虚块，10 个独立块和 6 次转置读取')
    sub='₁₂₃₄'
    for i in range(4):
        for j in range(4):
            x,y=24+j*81,20+i*53
            selected = {i,j}=={0,2}
            color = ORANGE if selected else (NAVY if i==j else TEAL if i<j else MID)
            bg = '#fee7d6' if selected else ('#d9e4ed' if i==j else PALE if i<j else '#e9eef1')
            d.rect(x,y,77,49,bg,3)
            name='G'+sub[min(i,j)]+sub[max(i,j)]+('ᵀ' if i>j else '')
            d.label(x+38,y+31,name,20,color,'middle',700 if selected else 500)
    d.line(380,24,380,225)
    d.label(414,51,'4 个虚块，16 个方向',23,NAVY,bold=700)
    for i,(color,words) in enumerate([(NAVY,'4  个对角块，完整保存'),(TEAL,'6  个上三角非对角块，直接读取'),(MID,'6  个下三角请求，交换复合指标')]):
        y=91+36*i
        d.dot(424,y-6,6,color)
        d.label(447,y,words,18)
    d.label(414,213,'例如，G₃₁ 直接读取 G₁₃ 的转置。',18,ORANGE,bold=700)
    d.write(out,'triangle')


def transfer(tables,out):
    order = 'stil6 stil8 stildz stilbene naph6 naph8 naphdz naphthalene tpedz tpe rpsb6 fulvene fulaug nitro'.split()
    labels={'stilbene':'二苯乙烯','naphthalene':'萘','tpe':'TPE','rpsb6':'RPSB6⁺','fulvene':'富烯','nitromethane':'硝基甲烷'}
    basis={'cc-pvdz':'DZ','aug-cc-pvdz':'aug-DZ','aug-cc-pvtz':'aug-TZ'}
    a,b=[{r['case']:r for r in load(tables/g/'cases.csv') if r['kind']=='force'} for g in ['teams','conf']]
    d=Figure(532,'逐配置加速比，包含能量和单态解析梯度')
    d.label(20,29,'分子',16,MID)
    d.label(148,29,'基组',16,MID)
    d.label(232,29,'CAS',16,MID)
    def xp(v):
        return 320+205*(v-1)
    for k in [1,1.5,2,2.5,3]:
        x=xp(k)
        d.label(x,29,f'{k:g}×',15,TEAL if k==2 else MID,'middle')
        d.line(x,44,x,478,GREY if k==2 else LINE,1.4 if k==2 else 1, '4,3' if k==2 else '')
    d.dot(762,23,5,TEAL)
    d.label(773,29,'常规',16,TEAL)
    d.dot(832,23,5,'white',NAVY)
    d.label(842,29,'严格',16,NAVY)
    d.line(18,41,882,41)
    for i,n in enumerate(order):
        r=a[n]
        y=60+i*31
        low,high=[float(rows[n]['speed']) for rows in (a,b)]
        if i and r['family']!=a[order[i-1]]['family']:
            d.line(18,y-15,882,y-15)
        d.label(20,y+6,labels[r['family']]+(' *' if not int(r['all_ok']) else ''),16,ORANGE if n=='tpe' else NAVY)
        d.label(148,y+6,basis[r['basis']],16,MID)
        d.label(232,y+6,r['nelec']+','+r['active'],16,MID)
        d.line(xp(low),y,xp(high),y,GREY,2)
        d.dot(xp(high),y,5.6,'white',NAVY)
        d.dot(xp(low),y,5.4,TEAL)
        d.label(801,y+6,f'{low:.2f}',16,TEAL,'end',700)
        d.label(873,y+6,f'{high:.2f}',16,NAVY,'end')
    d.line(18,481,882,481)
    d.label(20,512,'DZ、aug-DZ、aug-TZ 分别代表 cc-pVDZ、aug-cc-pVDZ、aug-cc-pVTZ。',15,MID)
    d.label(875,512,'* 梯度复跑超限',15,ORANGE,'end',700)
    d.write(out,'transfer')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tables',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    stages(args.tables,args.out)
    triangle(args.out)
    transfer(args.tables,args.out)
