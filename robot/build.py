"""Generate the static showroom MJCF. Authoring units are millimetres."""
from pathlib import Path
from xml.etree import ElementTree as E
import math
import numpy as np
from PIL import Image
import mujoco
import tracks
from eyes import outline

ROOT = Path(__file__).parent
root = E.Element('mujoco', model='WALL-E')
sub = E.SubElement
sub(root,'compiler',angle='degree',fusestatic='false')
sub(root,'statistic',extent='.84',center='0 0 .35')
visual=sub(root,'visual')
sub(visual,'global',offwidth='1200',offheight='1200',azimuth='87',elevation='-14')
sub(visual,'map',zfar='120')
sub(visual,'quality',shadowsize='4096',offsamples='4')
sub(visual,'headlight',ambient='.55 .55 .57',diffuse='.22 .22 .22',specular='.22 .22 .22')
asset=sub(root,'asset')
sub(asset,'texture',type='skybox',builtin='flat',width='64',height='64',rgb1='.94 .94 .99')
world=sub(root,'worldbody')
sub(world,'light',pos='-.6 -1 1.6',type='directional',dir='.4 .6 -1',diffuse='.42 .39 .36')
sub(world,'light',pos='.7 .6 1', type='directional',dir='-.7 -.6 -.6',diffuse='.26 .27 .30',castshadow='false')
sub(world,'geom',type='plane',size='36 36 .1',rgba='.88 .89 .92 1')
sub(world,'camera',name='portrait',pos='-.12 -2.2 .86',xyaxes='1 -.055 0 .012 .217 .976',fovy='23')
sub(world,'camera',name='side',pos='1.55 -1.55 .94',xyaxes='1 1 0 -.18 .18 1',fovy='23')
fmt=lambda a:' '.join(f'{x:.7g}' for x in a)
mm=lambda a:fmt(np.array(a)*.001)
def part(parent,name,pos,rot=(0,0,0)):
    return sub(parent,'body',name=name,pos=mm(pos),euler=fmt(rot))
def geom(b,k,p,s,c,r=(0,0,0),**kw):
    if c.startswith('@'):
        kw['material']=c[1:]
    else:
        kw['rgba']=fmt([v/255 for v in bytes.fromhex(c)]+[1])
    if s: kw['size']=mm(s)
    return sub(b,'geom',type=k,pos=mm(p),euler=fmt(r),contype='0',conaffinity='0',**kw)
def box(b,p,s,c,r=(0,0,0)):
    geom(b,'box',p,s,c,r)
def disk(b,p,r,d,c,axis='y'):
    geom(b,'cylinder',p,(r,d),c,dict(x=(0,90,0),y=(90,0,0),z=(0,0,0))[axis])
def rod(b,a,z,r,c):
    g=geom(b,'capsule',(0,0,0),(r,),c)
    del g.attrib['pos'],g.attrib['euler']
    g.set('fromto',mm((*a,*z)))
rng=np.random.default_rng(42)
for name,rgb in [('gold',[222,158,70]),('steel',[149,141,134]),('iron',[69,56,49]),('rubber',[42,39,38])]:
    n=512
    def noise(w,h):
        return np.array(Image.fromarray(rng.normal(size=(h,w)).astype('f')).resize((n,n),Image.Resampling.BICUBIC))
    y,x=np.indices((n,n))
    dist=np.minimum.reduce([x,y,n-x,n-y])
    rust=noise(12,12)*6+noise(64,64)*4+noise(n,n)*3
    wear=dist<rust+10
    a=np.zeros((n,n,3))+rgb
    if name!='rubber':
        a[wear]=[79,45,31]
        a[dist<rust*.45+2]=[161,147,127]
    a+=(noise(16,16)*9+noise(n,4)*6+noise(n,n)*10)[:,:,None]
    Image.fromarray(np.clip(a,0,255).astype('uint8')).save(ROOT/(name+'.png'))
    sub(asset,'texture',name=name,type='cube',file=name+'.png',gridsize='1 1',gridlayout='U')
    sub(asset,'material',name=name,texture=name,specular='.26',shininess='.32')
G,S,I,B='@gold','@steel','@iron','222022'
base=part(world,'chassis',(0,0,0))
def add(kind,pos,size,color,angle=0):
    if kind=='box':
        box(base,pos,size,'@rubber' if color=='2e2e2e' else color,(math.degrees(angle),0,0))
        if color=='2e2e2e':
            x,y,z=pos
            for side in [-1,1]:
                box(base,(x+side*44,y+4*math.sin(angle),z-4*math.cos(angle)),(9,7,1.5),'332f2e',(math.degrees(angle),0,0))
    else:
        disk(base,pos,*size,color,'x')
tracks.build(add)
disk(base,(0,0,95),34,205,I,'x')
for i in [-1,1]:
    rod(base,(i*92,0,138),(i*140,0,90),30,I)
box(base,(0,0,235),(154,135,108),G)
for x in [-84,0,84]:
    for _ in range(37):
        a=x+rng.normal()*5
        z=216+abs(rng.normal())*55
        if z<333:
            box(base,(a,-136.5,z),(rng.uniform(.4,1.7),.65,rng.uniform(.5,5)),rng.choice(['75412a','a05c31','c48549']))
box(base,(0,0,129),(159,139,8),I)
box(base,(0,0,382),(152,134,42),I)
box(base,(0,0,427),(158,140,9),S)
box(base,(0,0,438),(141,121,3),G)
for i in [-1,1]:
    for j in [-1,1]:
        box(base,(i*152,j*134,153),(8,8,26),S)
        box(base,(i*125,j*109,442),(23,8,3),I)
    box(base,(i*114,-137,383),(37,5,33),B)
    box(base,(i*114,-144,377),(34,4,14),S)
    box(base,(i*114,-142,402),(35,4,6),I)
    for z in [155,326,355,410]:
        disk(base,(i*155,0,z),7,3,S,'x')
    for y in range(-86,100,16):
        box(base,(i*155,y,295),(2,4,22),I)
for x in [-84,0,84]:
    box(base,(x,-136,275),(5,3,63),I)
    box(base,(x+3,-139,275),(2,1,60),G)
box(base,(0,-140,381),(71,8,44),S)
box(base,(30,-149,381),(28,2,33),B)
box(base,(39,-152,378),(10,1,15),'9c933e')
for z in range(366,394,4): box(base,(39,-154,z),(9,1,1),'5a552a')
box(base,(27,-152,402),(18,1,1),'ddcc71')
disk(base,(16,-153,393),4,1,'dcb64d')
box(base,(-32,-149,395),(25,2,15),B)
for x in [-48,-32,-16]: box(base,(x,-152,395),(1,2,15),S)
for z in range(383,411,7): box(base,(-32,-153,z),(25,3,1),S)
box(base,(-46,-151,361),(11,3,10),'461d19')
for z in [340,421]: box(base,(0,-150,z),(72,3,3),I)
for x in [-67,67]: box(base,(x,-150,380),(3,3,41),S)
# Raised lettering
for j,letter in enumerate('WALLE'):
    x=-38+j*35
    if j==4: disk(base,(x,-139,159),18,3,'b72928')
    for a,b,w,h in {'W':[(-11,0,3,10),(11,0,3,10),(0,-2,3,8),(0,-8,12,3)],
        'A':[(-9,0,3,10),(9,0,3,10),(0,8,10,3),(0,-1,10,2)],
        'L':[(-8,0,3,10),(0,-8,11,3)],'E':[(-8,0,2,9),(0,8,10,2),(0,0,10,2),(0,-8,10,2)]}[letter]:
        box(base,(x+a,-144,159+b),(w,1,h),'fffafa' if j==4 else B)
neck=part(base,'neck',(0,0,442))
for z,r,h,c in [(12,27,12,I),(39,21,19,G),(72,23,17,G),(95,24,7,B),(110,23,9,I)]:
    disk(neck,(0,0,z),r,h,c,'z')
for z in [37,110]:
    disk(neck,(0,0,z),22,31,G,'x')
    disk(neck,(0,0,z),12,34,I,'x')
head=part(neck,'head',(0,-24,163),(0,14,0))
box(head,(0,0,0),(27,23,24),I)
for i in [-1,1]:
    eye=part(head,'eye'+str(i),(i*82,0,0),(0,0,0))
    pts=np.array(outline())*[i,1]
    for k,(scale,y,d,c) in enumerate([(1,0,43,I),(.962,-44,2,S),(.89,-47,1,'cdc4b8')]):
        name=f'lens{i}_{k}'
        vertices=[(x*scale*(.89 if dy>0 and k==0 else 1),dy,z*scale) for dy in [-d,d] for x,z in pts]
        sub(asset,'mesh',name=name,vertex=mm(np.ravel(vertices)))
        geom(eye,'mesh',(0,y,0),None,c,mesh=name)
    for y,r,c in [(-49,42,I),(-52,39,S),(-54,36,B),(-56,32,'353642')]:
        disk(eye,(-i*9,y,0),r,2,c)
    geom(eye,'ellipsoid',(-i*9,-58,0),(30,9,30),'181a24')
    geom(eye,'ellipsoid',(-i*9-16,-66,12),(4,1,9),'abaeb9',(0,25,0))
    for x,z in [(-57,34),(49,5),(27,-37)]:
        disk(eye,(x*i,-49,z),5,2,I)
        disk(eye,(x*i,-52,z),2,1,B)
    for a,b in zip([(i*20,0,-50),(i*40,0,-66),(i*58,0,-64)],[(i*40,0,-66),(i*58,0,-64),(i*70,0,-38)]):
        rod(head,a,b,8,B)
    arm=part(base,'arm'+str(i),(i*198,-62,317 if i<0 else 264),((13 if i<0 else 60),(-12 if i<0 else 9),0))
    if i>0: rod(base,(179,-62,317),(198,-62,264),25,I)
    disk(base,(i*173,-62,317),25,28,I,'x')
    disk(arm,(0,0,0),28,30,G,'x')
    disk(arm,(0,0,0),18,32,I,'x')
    for z,r,h,c in [(54,29,54,G),(58,31,42,I),(112,33,9,G),(121,29,6,I),(152,12,28,S)]:
        disk(arm,(0,0,z),r,h,c,'z')
    box(arm,(0,-29,57),(15,3,43),G)
    hand=part(arm,'hand'+str(i),(0,0,177),((20 if i<0 else -62),(-16 if i<0 else -105),20))
    disk(hand,(0,0,0),15,43,I,'x')
    for x in [-22,22]:
        box(hand,(x,0,36),(20,12,39),S)
        box(hand,(x,-8,90),(20,12,21),S,(22,0,0))
        disk(hand,(x,0,7),11,21,S,'x')
    box(hand,(0,-36,33),(16,10,34),S,(-26,0,0))
    box(hand,(0,-43,74),(16,10,16),S,(21,0,0))
E.indent(root)
path=ROOT/'wall_e.xml'
E.ElementTree(root).write(path)
m=mujoco.MjModel.from_xml_path(str(path))
data=mujoco.MjData(m)
mujoco.mj_forward(m,data)
print(m.ngeom, 'geoms')
if __name__=='__main__':
    with mujoco.Renderer(m,1000,1000,max_geom=3000) as renderer:
        for view in ['portrait','side']:
            renderer.update_scene(data,camera=view)
            Image.fromarray(renderer.render()).save(ROOT/(view+'.png'))
