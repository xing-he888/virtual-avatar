"""MuJoCo differential drive demonstration, using the existing shell."""
import math
from pathlib import Path
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from keys import command

ROOT = Path(__file__).resolve().parent
add = ET.SubElement

def model(*, environment=None):
    xml = ET.parse(ROOT/'wall_e.xml').getroot()
    for tex in xml.findall('asset/texture[@file]'):
        tex.set('file', str(ROOT/tex.get('file')))
    add(xml,'option',timestep='.002',integrator='implicitfast',cone='elliptic')
    asset = xml.find('asset')
    add(asset,'texture',name='floor',type='2d',builtin='checker',width='512',height='512',
        rgb1='.24 .32 .37',rgb2='.31 .4 .46',mark='edge',markrgb='.48 .58 .62')
    add(asset,'material',name='tiles',texture='floor',texrepeat='1 1',texuniform='true')
    world=xml.find('worldbody')
    floor=world.find('geom')
    floor.set('material','tiles')
    floor.attrib.pop('rgba')
    body=world.find('body')
    body.set('pos','0 0 .004')
    add(body,'freejoint')
    add(body,'inertial',mass='10',pos='0 0 .19',diaginertia='.42 .46 .52')
    # Visual meshes don't contribute mass. Keep head independently steerable.
    for g in body.iter('geom'):
        g.set('mass','0')
    neck=body.find('body[@name="neck"]')
    add(neck,'inertial',mass='.6',pos='0 0 .12',diaginertia='.006 .006 .005')
    add(neck,'joint',name='pan',axis='0 0 1',range='-55 55',damping='.18')
    actuators=add(xml,'actuator')
    invisible=dict(rgba='0 0 0 0',group='3')
    add(body,'geom',type='box',size='.158 .14 .16',pos='0 0 .28',**invisible)
    for sign,name in [(1,'left'),(-1,'right')]:
        wheel=add(body,'body',name=name,pos=f'{sign*.24} 0 .065')
        add(wheel,'joint',name=name,axis='1 0 0',armature='.002')
        add(wheel,'geom',type='sphere',size='.065',mass='.5',friction='1.4 .001 .001',**invisible)
        add(actuators,'velocity',joint=name,kv='1.6',forcerange='-2 2')
        add(body,'geom',type='sphere',size='.025',pos=f'0 {sign*.158} .026',
            priority='1',friction='.015 .001 .001',**invisible)
    add(actuators,'position',joint='pan',kp='6')
    if environment is not None:
        environment(world, body)
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))

speeds={'forward':(5,5),'back':(-5,-5),'left':(-3,3),'right':(3,-3),'stop':(0,0)}

def drive(d,mode):
    t=d.time%12
    if mode=='demo':
        action=next(a for end,a in [(1,'stop'),(3,'forward'),(4.4,'left'),(5,'stop'),
                    (7.8,'right'),(8.4,'stop'),(9.8,'left'),(11.8,'back'),(12,'stop')] if t<end)
    else:
        action=mode
    d.ctrl[:]=(*speeds[action],.57*math.sin(2.1*t) if mode=='demo' else 0)
    return action

def check(m):
    for mode in [*speeds,'demo']:
        d=mj.MjData(m)
        for _ in range(6000 if mode=='demo' else 500):
            drive(d,mode)
            mj.mj_step(m,d)
        x,y,z=d.qpos[:3]
        yaw=2*math.atan2(d.qpos[6],d.qpos[3])
        print(mode, np.round([x,y,z,yaw],4))
        assert abs(z)<.01 and np.isfinite(d.qpos).all()
        if mode in ('forward','back'):
            assert abs(y+speeds[mode][0]*.065)<.06 and abs(x)<.01
        if mode in ('left','right'):
            assert abs(yaw+speeds[mode][0]*.27)<.12 and math.hypot(x,y)<.03
        if mode in ('stop','demo'):
            assert math.hypot(x,y)<.08 and abs(yaw)<.1

if __name__=='__main__':
    import sys
    m=model()
    if '--check' in sys.argv:
        check(m)
    else:
        from display_sim import show
        show(m,drive,command,voice_mode='--voice' in sys.argv,spoken_demo='--spoken-demo' in sys.argv)
